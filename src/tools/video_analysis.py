from google import genai
from google.genai import types
import os

from smolagents.tools import Tool

from src.tools.download_video import download_video


class AnalyzeVideo(Tool):
    name = "analyze_video"
    description = "Analyze video given an url, and reply questions about it"
    inputs = {
        "url": {"type": "string", "description": "Url contain the video"},
        "prompt": {"type": "string", "description": "Question about video"},
    }
    output_type = "string"

    def forward(self, url: str, prompt: str) -> str:
        # Download del video
        res, frames = download_video(url=url)
        if "NOT downloaded" in res:
            return "Error in downloading video, you can't download this video and analyze it with this tool"

        parts = [types.Part.from_text(text=prompt)]
        for buffer_frame in frames:
            parts.append(
                types.Part.from_bytes(mime_type="image/jpeg", data=buffer_frame)
            )

        # Ask to model (implementazione API logica)
        content = types.Content(role="user", parts=parts)
        with genai.Client(api_key=os.getenv(key="GOOGLE_API_KEY")) as client:
            response = client.models.generate_content(
                model="gemini-2.5-flash", contents=[content]
            )

        return response.text

    def __init__(self, *args, **kwargs):
        self.is_initialized = False
