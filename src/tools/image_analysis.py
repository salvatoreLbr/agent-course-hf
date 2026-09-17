import requests
from google.genai import types
from google import genai
import os
from smolagents.tools import Tool


class AnalyzeImage(Tool):
    name = "analyze_image"
    description = (
        "Analyze an image from a URL or local path and answer questions about it."
    )
    inputs = {
        "image_path": {
            "type": "string",
            "description": "URL or local path to the image",
        },
        "prompt": {"type": "string", "description": "Question about the image"},
    }
    output_type = "string"

    def forward(self, image_path: str, prompt: str) -> str:
        # Caricamento dati (da URL o file locale)
        if image_path.startswith("http"):
            data = requests.get(image_path).content
        else:
            with open(image_path, "rb") as f:
                data = f.read()

        # Preparazione input per Gemini
        part_image = types.Part.from_bytes(mime_type="image/jpeg", data=data)
        part_text = types.Part.from_text(text=prompt)

        with genai.Client(api_key=os.getenv("GOOGLE_API_KEY")) as client:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[types.Content(role="user", parts=[part_image, part_text])],
            )
        return response.text

    def __init__(self, *args, **kwargs):
        self.is_initialized = False
