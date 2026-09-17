import os
from google.genai import types
from google import genai
from smolagents.tools import Tool


class AnalyzeAudio(Tool):
    name = "analyze_audio"
    description = "Analyze an audio file (e.g., .mp3, .wav) and answer questions about its content."
    inputs = {
        "file_path": {"type": "string", "description": "Local path to the audio file"},
        "prompt": {"type": "string", "description": "Question about the audio content"},
    }
    output_type = "string"

    def forward(self, file_path: str, prompt: str) -> str:
        # Lettura file audio
        with open(file_path, "rb") as f:
            audio_data = f.read()

        # Preparazione input audio
        # Gemini riconosce automaticamente il formato dai bytes,
        # ma specificare il mime_type è buona norma
        part_audio = types.Part.from_bytes(mime_type="audio/mp3", data=audio_data)
        part_text = types.Part.from_text(text=prompt)

        with genai.Client(api_key=os.getenv("GOOGLE_API_KEY")) as client:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[types.Content(role="user", parts=[part_audio, part_text])],
            )
        return response.text

    def __init__(self, *args, **kwargs):
        self.is_initialized = False
