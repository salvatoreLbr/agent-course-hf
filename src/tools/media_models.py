"""Access to the models used by the image, audio and video tools: Gemini or local."""

import base64
import os
from functools import lru_cache
from pathlib import Path

import av
import litellm
from faster_whisper import WhisperModel
from google import genai
from google.genai import types

from src.local_model import (
    LOCAL_API_BASE,
    LOCAL_API_KEY,
    LOCAL_MODEL_ID,
    NO_REASONING,
)

GEMINI_MODEL_ID = "gemini-2.5-flash"
LOCAL_MAX_TOKENS = 8192
# A direct answer is short: if it drags on, the model is repeating itself
LOCAL_MAX_TOKENS_NO_REASONING = 1500


def use_local(tool: str) -> bool:
    """
    Read VIDEO_BACKEND, AUDIO_BACKEND or IMAGE_BACKEND: "local" or "gemini". If not set,
    use Gemini when GOOGLE_API_KEY is available, otherwise the local model.
    """
    name = f"{tool.upper()}_BACKEND"
    default = "gemini" if os.getenv("GOOGLE_API_KEY") else "local"
    backend = (os.getenv(name) or default).strip().lower()
    if backend not in ("local", "gemini"):
        raise ValueError(f"{name} must be 'local' or 'gemini', got {backend!r}")
    return backend == "local"


def ask_gemini(media_parts: list[types.Part], prompt: str) -> str:
    parts = [*media_parts, types.Part.from_text(text=prompt)]
    with genai.Client(api_key=os.getenv("GOOGLE_API_KEY")) as client:
        response = client.models.generate_content(
            model=GEMINI_MODEL_ID,
            contents=[types.Content(role="user", parts=parts)],
        )
    if not response.text:
        raise RuntimeError("Gemini returned no answer")
    return response.text


def image_content(data: bytes, mime_type: str) -> dict:
    encoded = base64.b64encode(data).decode()
    url = f"data:{mime_type};base64,{encoded}"
    return {"type": "image_url", "image_url": {"url": url}}


def ask_local(content: list[dict], think: bool = True) -> str:
    """
    Query the local model. If reasoning uses up all the tokens and the answer is empty,
    retry once without it.
    """
    response = litellm.completion(
        model=LOCAL_MODEL_ID,
        api_base=LOCAL_API_BASE,
        api_key=LOCAL_API_KEY,
        messages=[{"role": "user", "content": content}],
        max_tokens=LOCAL_MAX_TOKENS if think else LOCAL_MAX_TOKENS_NO_REASONING,
        temperature=0.2,
        extra_body={} if think else NO_REASONING,
    )
    choice = response.choices[0]
    answer = (choice.message.content or "").strip()
    if not answer and think:
        return ask_local(content, think=False)
    if not answer:
        raise RuntimeError(
            f"The local model returned no answer (finish_reason={choice.finish_reason})"
            ": its context length may be too small"
        )
    if choice.finish_reason == "length":
        answer += "\n[Answer cut because too long: ask a simpler question]"
    return answer


@lru_cache(maxsize=1)
def load_whisper() -> WhisperModel:
    # The first use downloads the model (about 0.5 GB for "small")
    name = os.getenv("WHISPER_MODEL") or "small"
    return WhisperModel(name, device="cpu", compute_type="int8")


def transcribe(path: str | Path) -> str:
    """Transcribe an audio or video file locally; empty string if there is no speech."""
    with av.open(str(path)) as container:
        if not container.streams.audio:
            return ""
    segments, _ = load_whisper().transcribe(str(path), vad_filter=True)
    return "\n".join(
        f"[{s.start:.0f}s-{s.end:.0f}s] {s.text.strip()}" for s in segments
    )
