import json
import logging
import os
from datetime import datetime
from pathlib import Path

import yaml
from dotenv import load_dotenv
from smolagents import CodeAgent, InferenceClientModel, LiteLLMModel
from smolagents.models import ChatMessage, MessageRole

from src.attachments import describe_attachment
from src.local_model import (
    LOCAL_API_BASE,
    LOCAL_API_KEY,
    LOCAL_MODEL_ID,
    NO_REASONING,
)
from src.parse_log import main
from src.reviewer import Reviewer, reviewer_enabled
from src.tools.audio_analysis import AnalyzeAudio
from src.tools.final_answer import FinalAnswerTool
from src.tools.image_analysis import AnalyzeImage
from src.tools.read_file import ReadFileTool, ReadTableTool
from src.tools.video_analysis import AnalyzeVideo
from src.tools.visit_webapp import VisitWebpageTool
from src.tools.web_search import WebSearchTool
from src.tools.wikipedia import WikipediaPageTool, WikipediaSearchTool

# Does not override variables already set in the environment
load_dotenv()

logger = logging.getLogger(__name__)

REASONING_DIR = Path("reasoning_files")

MAX_STEPS = 12
PLANNING_INTERVAL = 4
# The smolagents default (30s) would interrupt local video analysis
CODE_TIMEOUT_SECONDS = 600
PLAN_STOP = "<end_plan>"  # smolagents only uses it when asking for a plan
FALLBACK_ERROR = "Error in generating final LLM output"

# GAIA grades by exact match: the format of the answer matters too
ANSWER_INSTRUCTIONS = """Your final answer is graded by exact match, so its format matters. Rules for the value passed to `final_answer`:
- Pass ONLY the answer, as a string: no explanation, no full sentence, no prefix such as "FINAL ANSWER:", no markdown.
- If a number is asked for, write it in digits, without thousands separators and without units or symbols ($, %), unless the question asks for them.
- If a text is asked for, use as few words as possible, without a leading article and without abbreviations, unless the question asks for them.
- If a list is asked for, separate the items with a comma and a space, and apply the rules above to each item.
- Formatting requested by the question (order, decimals, units, notation) always takes precedence over these rules.
Before calling `final_answer`, re-read the question and check that the answer has exactly the requested form."""

RESEARCH_INSTRUCTIONS = """How to research:
- The question may be read in more than one way. If two searches do not confirm your reading of it, do not rephrase the same search: list the other possible readings and check them.
- Never present a guess as a fact: base the answer on what the tools returned."""

PLANNING_RULES = """

Rules for the survey and the plan:
- Copy the question word for word in 1.1, without rephrasing it.
- List every ambiguous term of the question with all its plausible readings. Do not discard a reading unless a tool result rules it out.
- If previous searches did not confirm a reading, the plan must start from a different one.
- Facts that no tool returned are guesses: do not list them as learned."""


def truncate_at_stop(text: str, stop_sequences: list[str] | None) -> str:
    """Cut the text at the first stop sequence, excluded."""
    positions = [text.find(stop) for stop in stop_sequences or []]
    return text[: min((p for p in positions if p >= 0), default=len(text))]


class LocalReasoningModel(LiteLLMModel):
    """
    LM Studio applies stop sequences to the reasoning too: if the model mentions
    "</code>" while thinking, the answer is empty. So they are applied here instead,
    to the text of the answer only.
    """

    def generate(self, messages, stop_sequences=None, **kwargs):
        if stop_sequences and PLAN_STOP in stop_sequences:
            # Reasoning about a plan costs minutes without a useful improvement
            kwargs["extra_body"] = NO_REASONING
        message = super().generate(messages, stop_sequences=None, **kwargs)
        if isinstance(message.content, str):
            message.content = truncate_at_stop(message.content, stop_sequences)
        return message


def use_cloud_model() -> bool:
    """Read AGENT_BACKEND: "local" (LM Studio, default) or "hf"."""
    backend = os.getenv("AGENT_BACKEND", "local").strip().lower()
    if backend not in ("local", "hf"):
        raise ValueError(f"AGENT_BACKEND must be 'local' or 'hf', got {backend!r}")
    return backend == "hf"


class BasicAgent:
    def __init__(self, cloud_model: bool | None = None):
        if cloud_model is None:
            cloud_model = use_cloud_model()
        with open("prompts.yaml", encoding="utf-8") as stream:
            prompt_templates = yaml.safe_load(stream)
        # When steps run out, smolagents uses this prompt without the system prompt
        prompt_templates["final_answer"]["post_messages"] += (
            "\n\n" + ANSWER_INSTRUCTIONS
        )
        # The planning prompts do not include the system prompt either
        for name in ("initial_plan", "update_plan_post_messages"):
            prompt_templates["planning"][name] += PLANNING_RULES

        if cloud_model:
            model = InferenceClientModel(
                max_tokens=2096,
                temperature=0.5,
                model_id="Qwen/Qwen2.5-Coder-32B-Instruct",
                custom_role_conversions=None,
            )
        else:
            model = LocalReasoningModel(
                model_id=LOCAL_MODEL_ID,
                api_base=LOCAL_API_BASE,
                api_key=LOCAL_API_KEY,
                max_tokens=16384,
                temperature=0.6,
            )
        self.model = model
        # The reviewer uses the same model, but without the agent's history
        self.reviewer = Reviewer(self._ask_model) if reviewer_enabled() else None
        self.agent = CodeAgent(
            model=model,
            tools=[
                WebSearchTool(),
                WikipediaSearchTool(),
                WikipediaPageTool(),
                VisitWebpageTool(),
                AnalyzeVideo(),
                AnalyzeAudio(),
                AnalyzeImage(),
                ReadFileTool(),
                ReadTableTool(),
                FinalAnswerTool(),
            ],
            max_steps=MAX_STEPS,
            verbosity_level=2,
            planning_interval=PLANNING_INTERVAL,
            prompt_templates=prompt_templates,
            instructions=f"{RESEARCH_INSTRUCTIONS}\n\n{ANSWER_INSTRUCTIONS}",
            executor_kwargs={"timeout_seconds": CODE_TIMEOUT_SECONDS},
            step_callbacks=[self.reviewer.review_step] if self.reviewer else None,
            final_answer_checks=(
                [self.reviewer.review_answer] if self.reviewer else None
            ),
        )

    def _ask_model(self, prompt: str, think: bool) -> str:
        content = [{"type": "text", "text": prompt}]
        options = {}
        if not think and isinstance(self.model, LocalReasoningModel):
            options["extra_body"] = NO_REASONING
        message = self.model.generate(
            [ChatMessage(role=MessageRole.USER, content=content)], **options
        )
        return message.content or ""

    def __call__(self, question: str, file_path: Path | None = None) -> str:
        logger.info("Question received: %.50s...", question)
        if file_path:
            question = f"{question}\n\n{describe_attachment(file_path)}"
        try:
            task = (
                self.reviewer.review_question(question) if self.reviewer else question
            )
            result = self.agent.run(task)
            # smolagents returns this error as if it were an answer
            if result is None or FALLBACK_ERROR in str(result):
                raise RuntimeError(f"Agent produced no answer: {result}")
        except Exception:
            # The error is propagated: the caller must not mistake it for an answer
            logger.exception("The agent failed")
            raise
        finally:
            self._save_reasoning()
        # The scoring API only accepts str/int/float
        answer = str(result).strip()
        logger.info("Answer: %s", answer)
        return answer

    def _save_reasoning(self) -> None:
        """Save log and report. An error here must not lose the answer."""
        try:
            REASONING_DIR.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            log_path = REASONING_DIR / f"reasoning_{timestamp}.json"
            # The memory holds the whole dialogue, thoughts included
            history = [step.dict() for step in self.agent.memory.steps]
            with open(log_path, "w", encoding="utf-8") as f:
                json.dump(history, f, indent=4, default=str)
            main(log_path)
        except Exception:
            logger.exception("Could not save the reasoning log")
