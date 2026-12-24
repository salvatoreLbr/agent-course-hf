from datetime import datetime
import yaml
import json
import os
from pathlib import Path

from smolagents import CodeAgent, LiteLLMModel, InferenceClientModel

from src.tools.audio_analysis import AnalyzeAudio
from src.tools.final_answer import FinalAnswerTool
from src.tools.image_analysis import AnalyzeImage
from src.tools.web_search import DuckDuckGoSearchTool
from src.tools.video_analysis import AnalyzeVideo
from src.tools.visit_webapp import VisitWebpageTool
from src.parse_log import main

import litellm

litellm._turn_on_debug()


# --- Basic Agent Definition ---
class BasicAgent:
    def __init__(self, inference_model: bool = True):
        print("BasicAgent initialized.")
        with open("prompts.yaml", "r") as stream:
            prompt_templates = yaml.safe_load(stream)
            final_answer = FinalAnswerTool()
            # If the agent does not answer, the model is overloaded, please use another model or the following Hugging Face Endpoint that also contains qwen2.5 coder:
            # model_id='https://pflgm2locj2t89co.us-east-1.aws.endpoints.huggingface.cloud'
        if inference_model:
            model = InferenceClientModel(
                max_tokens=2096,
                temperature=0.5,
                model_id="Qwen/Qwen2.5-Coder-32B-Instruct",  # it is possible that this model may be overloaded
                # model_id="zai-org/GLM-5.2:zai-org",
                custom_role_conversions=None,
            )
        else:
            # model = LiteLLMModel(
            #     model_id="gemini/gemini-2.5-flash-lite",
            #     max_tokens=2096,
            #     temperature=0.5,
            # )
            model = LiteLLMModel(
                model_id="lm_studio/qwen3.6-27b",     # prefisso lm_studio/ + id del modello
                api_base="http://localhost:1234/v1",
                api_key="lm-studio",                  # valore qualsiasi, LM Studio non lo verifica
                max_tokens=16384,
                temperature=0.6,
            )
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
            max_steps=5,
            verbosity_level=2,
            planning_interval=1,
            prompt_templates=prompt_templates,
        )

    def __call__(self, question: str) -> str:
        print(f"Agent received question (first 50 chars): {question[:50]}...")
        try:
            result = self.agent.run(question)
            self._save_reasoning()
            print(f"Agent returning a thinked answer: {result}")
            return result
        except Exception as e:
            self._save_reasoning()
            print(f"Exception: {e.args[0]}")
            fixed_answer = "This is a default answer."
            print(f"Agent returning fixed answer: {fixed_answer}")
            return fixed_answer

    def _save_reasoning(
        self,
        filename=f"reasoning_files/reasoning_{datetime.strftime(datetime.today(), '%Y%m%d%H%M%s')}.json",
    ):
        reasoning_folder_path = Path("reasoning_files")
        if not reasoning_folder_path.exists():
            reasoning_folder_path.mkdir()
        # La memoria contiene tutta la cronologia del dialogo (inclusi i pensieri)
        history = [step.dict() for step in self.agent.memory.steps]
        with open(filename, "w") as f:
            json.dump(history, f, indent=4)
        cur_path = Path(os.getcwd())
        main(cur_path.joinpath(filename))
