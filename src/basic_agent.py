from datetime import datetime
import yaml
import json
import os
import traceback
from pathlib import Path

from dotenv import load_dotenv
from smolagents import CodeAgent, LiteLLMModel, InferenceClientModel

from src.local_model import LOCAL_API_BASE, LOCAL_API_KEY, LOCAL_MODEL_ID
from src.tools.audio_analysis import AnalyzeAudio
from src.tools.final_answer import FinalAnswerTool
from src.tools.image_analysis import AnalyzeImage
from src.tools.web_search import DuckDuckGoSearchTool
from src.tools.video_analysis import AnalyzeVideo
from src.tools.visit_webapp import VisitWebpageTool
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
FALLBACK_ERROR = "Error in generating final LLM output"

# GAIA valuta con exact match: conta anche il formato della risposta
ANSWER_INSTRUCTIONS = """Your final answer is graded by exact match, so its format matters. Rules for the value passed to `final_answer`:
- Pass ONLY the answer, as a string: no explanation, no full sentence, no prefix such as "FINAL ANSWER:", no markdown.
- If a number is asked for, write it in digits, without thousands separators and without units or symbols ($, %), unless the question asks for them.
- If a text is asked for, use as few words as possible, without a leading article and without abbreviations, unless the question asks for them.
- If a list is asked for, separate the items with a comma and a space, and apply the rules above to each item.
- Formatting requested by the question (order, decimals, units, notation) always takes precedence over these rules.
Before calling `final_answer`, re-read the question and check that the answer has exactly the requested form."""


def truncate_at_stop(text: str, stop_sequences: list[str] | None) -> str:
    """Taglia il testo alla prima stop sequence, esclusa."""
    positions = [text.find(stop) for stop in stop_sequences or []]
    return text[: min((p for p in positions if p >= 0), default=len(text))]


class LocalReasoningModel(LiteLLMModel):
    """LM Studio applica le stop sequence anche al ragionamento: se il modello cita
    "</code>" mentre pensa, la risposta resta vuota. Le applichiamo quindi qui, solo
    al testo della risposta."""

    def generate(self, messages, stop_sequences=None, **kwargs):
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
        #: Set CodeAgent
        self.agent = CodeAgent(
            model=model,
            tools=[
                DuckDuckGoSearchTool(),
                VisitWebpageTool(),
                AnalyzeVideo(),
                AnalyzeAudio(),
                AnalyzeImage(),
                final_answer,
            ],  ## add your tools here (don't remove final answer)
            max_steps=MAX_STEPS,
            verbosity_level=2,
            planning_interval=PLANNING_INTERVAL,
            prompt_templates=prompt_templates,
            instructions=ANSWER_INSTRUCTIONS,
            executor_kwargs={"timeout_seconds": CODE_TIMEOUT_SECONDS},
        )

    def __call__(self, question: str) -> str:
        print(f"Agent received question (first 50 chars): {question[:50]}...")
        try:
            result = self.agent.run(question)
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
