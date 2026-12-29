from datetime import datetime
import yaml
import json
import os
import traceback
from pathlib import Path

from dotenv import load_dotenv
from smolagents import CodeAgent, LiteLLMModel, InferenceClientModel
from smolagents.models import ChatMessage, MessageRole

from src.attachments import describe_attachment
from src.local_model import (
    LOCAL_API_BASE,
    LOCAL_API_KEY,
    LOCAL_MODEL_ID,
    NO_REASONING,
)
from src.reviewer import Reviewer, reviewer_enabled
from src.tools.audio_analysis import AnalyzeAudio
from src.tools.final_answer import FinalAnswerTool
from src.tools.image_analysis import AnalyzeImage
from src.tools.web_search import WebSearchTool
from src.tools.read_file import ReadFileTool, ReadTableTool
from src.tools.video_analysis import AnalyzeVideo
from src.tools.visit_webapp import VisitWebpageTool
from src.tools.wikipedia import WikipediaPageTool, WikipediaSearchTool
from src.parse_log import main

import litellm

litellm._turn_on_debug()

# Non sovrascrive le variabili già presenti nell'ambiente
load_dotenv()

REASONING_DIR = Path("reasoning_files")

MAX_STEPS = 12
PLANNING_INTERVAL = 4
# Il default di smolagents (30s) interromperebbe l'analisi locale dei video
CODE_TIMEOUT_SECONDS = 600
PLAN_STOP = "<end_plan>"  # smolagents la usa solo quando chiede un piano
FALLBACK_ERROR = "Error in generating final LLM output"

# GAIA valuta con exact match: conta anche il formato della risposta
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
    """Taglia il testo alla prima stop sequence, esclusa."""
    positions = [text.find(stop) for stop in stop_sequences or []]
    return text[: min((p for p in positions if p >= 0), default=len(text))]


class LocalReasoningModel(LiteLLMModel):
    """LM Studio applica le stop sequence anche al ragionamento: se il modello cita
    "</code>" mentre pensa, la risposta resta vuota. Le applichiamo quindi qui, solo
    al testo della risposta."""

    def generate(self, messages, stop_sequences=None, **kwargs):
        if stop_sequences and PLAN_STOP in stop_sequences:
            # Ragionare su un piano costa minuti e non lo migliora in modo utile
            kwargs["extra_body"] = NO_REASONING
        message = super().generate(messages, stop_sequences=None, **kwargs)
        if isinstance(message.content, str):
            message.content = truncate_at_stop(message.content, stop_sequences)
        return message


def use_cloud_model() -> bool:
    """Legge AGENT_BACKEND: "local" (LM Studio, default) oppure "hf"."""
    backend = os.getenv("AGENT_BACKEND", "local").strip().lower()
    if backend not in ("local", "hf"):
        raise ValueError(f"AGENT_BACKEND must be 'local' or 'hf', got {backend!r}")
    return backend == "hf"


# --- Basic Agent Definition ---
class BasicAgent:
    def __init__(self, cloud_model: bool | None = None):
        if cloud_model is None:
            cloud_model = use_cloud_model()
        print("BasicAgent initialized.")
        #: Get prompt llm model
        with open("prompts.yaml", "r") as stream:
            prompt_templates = yaml.safe_load(stream)
            # A step esauriti smolagents usa questo prompt, senza il system prompt
            prompt_templates["final_answer"]["post_messages"] += (
                "\n\n" + ANSWER_INSTRUCTIONS
            )
            # Nemmeno i prompt dei piani contengono il system prompt
            for name in ("initial_plan", "update_plan_post_messages"):
                prompt_templates["planning"][name] += PLANNING_RULES
            final_answer = FinalAnswerTool()
        #: Set model in cloud or local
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
        #: Il controllore usa lo stesso modello, ma senza la cronologia dell'agente
        self.reviewer = Reviewer(self._ask_model) if reviewer_enabled() else None
        #: Set CodeAgent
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
                final_answer,
            ],  ## add your tools here (don't remove final answer)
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
        print(f"Agent received question (first 50 chars): {question[:50]}...")
        if file_path:
            question = f"{question}\n\n{describe_attachment(file_path)}"
        try:
            task = (
                self.reviewer.review_question(question) if self.reviewer else question
            )
            result = self.agent.run(task)
            # smolagents restituisce questo errore come se fosse una risposta
            if result is None or FALLBACK_ERROR in str(result):
                raise RuntimeError(f"Agent produced no answer: {result}")
        except Exception:
            # L'errore viene propagato: chi chiama non deve scambiarlo per una risposta
            traceback.print_exc()
            raise
        finally:
            self._save_reasoning()
        # L'API di valutazione accetta solo str/int/float
        answer = str(result).strip()
        print(f"Agent returning answer: {answer}")
        return answer

    def _save_reasoning(self) -> None:
        """Salva log e report. Un errore qui non deve far perdere la risposta."""
        try:
            REASONING_DIR.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            log_path = REASONING_DIR / f"reasoning_{timestamp}.json"
            # La memoria contiene tutta la cronologia del dialogo (inclusi i pensieri)
            history = [step.dict() for step in self.agent.memory.steps]
            with open(log_path, "w", encoding="utf-8") as f:
                json.dump(history, f, indent=4, default=str)
            main(log_path)
        except Exception as e:
            print(f"Impossibile salvare il log del ragionamento: {e!r}")
