import base64
import os

import litellm
from google import genai
from google.genai import types
from smolagents.tools import Tool

from src.local_model import LOCAL_API_BASE, LOCAL_API_KEY, LOCAL_MODEL_ID
from src.tools.download_video import download_video

# Con questi limiti i fotogrammi stanno in un contesto locale ridotto
LOCAL_MAX_FRAMES = 24
LOCAL_MAX_WIDTH = 512


def get_video_backend() -> str:
    """
    Legge VIDEO_BACKEND: "local" (LM Studio) oppure "gemini". Se non è impostata usa
    Gemini quando c'è GOOGLE_API_KEY, altrimenti il modello locale.
    """
    default = "gemini" if os.getenv("GOOGLE_API_KEY") else "local"
    backend = (os.getenv("VIDEO_BACKEND") or default).strip().lower()
    if backend not in ("local", "gemini"):
        raise ValueError(f"VIDEO_BACKEND must be 'local' or 'gemini', got {backend!r}")
    return backend


def ask_gemini(frames: list[bytes], prompt: str) -> str:
    parts = [types.Part.from_text(text=prompt)]
    for frame in frames:
        parts.append(types.Part.from_bytes(mime_type="image/jpeg", data=frame))
    with genai.Client(api_key=os.getenv("GOOGLE_API_KEY")) as client:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[types.Content(role="user", parts=parts)],
        )
    return response.text


def ask_local(frames: list[bytes], prompt: str) -> str:
    intro = (
        f"These {len(frames)} images are frames sampled at regular intervals from one "
        "video, in chronological order. Use them to answer the question.\n\n"
    )
    content = [{"type": "text", "text": intro + prompt}]
    for frame in frames:
        data = base64.b64encode(frame).decode()
        image_url = {"url": f"data:image/jpeg;base64,{data}"}
        content.append({"type": "image_url", "image_url": image_url})
    response = litellm.completion(
        model=LOCAL_MODEL_ID,
        api_base=LOCAL_API_BASE,
        api_key=LOCAL_API_KEY,
        messages=[{"role": "user", "content": content}],
        max_tokens=8192,
        temperature=0.2,
    )
    answer = (response.choices[0].message.content or "").strip()
    if not answer:
        reason = response.choices[0].finish_reason
        raise RuntimeError(
            f"The local model returned no answer (finish_reason={reason}): "
            "its context length may be too small"
        )
    return answer


class AnalyzeVideo(Tool):
    name = "analyze_video"
    description = (
        "Analyze the images of a video given its url, and reply to questions about "
        "them. It cannot hear the audio."
    )
    inputs = {
        "url": {"type": "string", "description": "Url contain the video"},
        "prompt": {"type": "string", "description": "Question about video"},
    }
    output_type = "string"

    def forward(self, url: str, prompt: str) -> str:
        local = get_video_backend() == "local"
        limits = (
            {"max_frames": LOCAL_MAX_FRAMES, "max_width": LOCAL_MAX_WIDTH}
            if local
            else {}
        )
        res, frames = download_video(url=url, **limits)
        if not frames:
            return f"Error: you can't analyze this video with this tool. {res}"
        return ask_local(frames, prompt) if local else ask_gemini(frames, prompt)

    def __init__(self, *args, **kwargs):
        self.is_initialized = False
