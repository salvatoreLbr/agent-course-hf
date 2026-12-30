import mimetypes
from pathlib import Path

from google.genai import types
from smolagents.tools import Tool

from src.tools.media_models import ask_gemini, transcribe, use_local


class AnalyzeAudio(Tool):
    name = "analyze_audio"
    description = "Analyze an audio file (e.g., .mp3, .wav) and answer questions about its content."
    inputs = {
        "file_path": {"type": "string", "description": "Local path to the audio file"},
        "prompt": {"type": "string", "description": "Question about the audio content"},
    }
    output_type = "string"

    def forward(self, file_path: str, prompt: str) -> str:
        if use_local("audio"):
            # The agent needs the full text: answering the question is its job
            return f"Transcript:\n{transcribe(file_path) or '(no speech)'}"

        mime_type = mimetypes.guess_type(file_path)[0] or "audio/mpeg"
        audio = types.Part.from_bytes(
            mime_type=mime_type, data=Path(file_path).read_bytes()
        )
        return ask_gemini([audio], prompt)

    def __init__(self, *args, **kwargs):
        self.is_initialized = False
        if use_local("audio"):
            self.description = (
                "Transcribe the speech of an audio file (e.g., .mp3, .wav). It always "
                "returns the full transcript with timestamps, not an answer: print it "
                "and read it."
            )
