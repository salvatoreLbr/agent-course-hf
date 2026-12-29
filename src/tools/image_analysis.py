from pathlib import Path

import cv2
import numpy as np
import requests
from google.genai import types
from smolagents.tools import Tool

from src.tools.media_models import ask_gemini, ask_local, image_content, use_local

MAX_IMAGE_SIDE = 1536


def to_png(data: bytes) -> bytes:
    """Converte in PNG, così il tipo dichiarato è giusto per qualsiasi formato."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The file is not a readable image")
    scale = MAX_IMAGE_SIDE / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(
            image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )
    return cv2.imencode(".png", image)[1].tobytes()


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
            response = requests.get(image_path, timeout=30)
            response.raise_for_status()
            data = response.content
        else:
            data = Path(image_path).read_bytes()

        image = to_png(data)
        if use_local("image"):
            question = {"type": "text", "text": prompt}
            # Sulle immagini il ragionamento può durare minuti e finire senza risposta
            return ask_local([image_content(image, "image/png"), question], think=False)
        return ask_gemini(
            [types.Part.from_bytes(mime_type="image/png", data=image)], prompt
        )

    def __init__(self, *args, **kwargs):
        self.is_initialized = False
