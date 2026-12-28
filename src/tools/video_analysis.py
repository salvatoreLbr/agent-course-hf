from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlparse

from google.genai import types
from smolagents.tools import Tool
from smolagents.utils import truncate_content

from src.tools.download_video import download_video, extract_frames
from src.tools.media_models import (
    ask_gemini,
    ask_local,
    image_content,
    transcribe,
    use_local,
)

# Con questi limiti fotogrammi e trascrizione stanno in un contesto da 32k token
LOCAL_MAX_FRAMES = 48
LOCAL_MAX_WIDTH = 512
LOCAL_MAX_TRANSCRIPT_CHARS = 30000


def youtube_watch_url(url: str) -> str | None:
    """Riporta un link YouTube alla forma watch?v=ID; None se non è un video YouTube."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").removeprefix("www.").removeprefix("m.")
    path = parsed.path.strip("/").split("/")
    video_id = None
    if host == "youtu.be":
        video_id = path[0]
    elif host == "youtube.com":
        if path[0] == "watch":
            video_id = parse_qs(parsed.query).get("v", [None])[0]
        elif path[0] in ("shorts", "embed", "live") and len(path) > 1:
            video_id = path[1]
    return f"https://www.youtube.com/watch?v={video_id}" if video_id else None


def analyze_locally(url: str, prompt: str) -> str:
    with TemporaryDirectory() as tmp_dir:
        video_path, audio_path = download_video(url, tmp_dir, with_audio=True)
        frames = extract_frames(
            video_path, max_frames=LOCAL_MAX_FRAMES, max_width=LOCAL_MAX_WIDTH
        )
        transcript = transcribe(audio_path)

    transcript = truncate_content(transcript, LOCAL_MAX_TRANSCRIPT_CHARS)
    intro = (
        "Answer a question about a video. You are given frames sampled at regular "
        "intervals, each preceded by its time, and the transcript of the audio."
    )
    content = [{"type": "text", "text": intro}]
    for seconds, frame in frames:
        content.append({"type": "text", "text": f"[{seconds:.0f}s]"})
        content.append(image_content(frame, "image/jpeg"))
    outro = f"Transcript:\n{transcript or '(no speech)'}\n\nQuestion: {prompt}"
    content.append({"type": "text", "text": outro})
    return ask_local(content)


def analyze_with_gemini(url: str, prompt: str) -> str:
    youtube_url = youtube_watch_url(url)
    if youtube_url:
        # Gemini legge il video da YouTube, audio compreso, senza scaricarlo
        video = types.Part(file_data=types.FileData(file_uri=youtube_url))
        return ask_gemini([video], prompt)

    with TemporaryDirectory() as tmp_dir:
        video_path, _ = download_video(url, tmp_dir)
        frames = extract_frames(video_path)
    images = [types.Part.from_bytes(mime_type="image/jpeg", data=f) for _, f in frames]
    return ask_gemini(images, prompt)


class AnalyzeVideo(Tool):
    name = "analyze_video"
    description = "Analyze a video given its url, and reply to questions about it."
    inputs = {
        "url": {"type": "string", "description": "Url contain the video"},
        "prompt": {"type": "string", "description": "Question about video"},
    }
    output_type = "string"

    def forward(self, url: str, prompt: str) -> str:
        if use_local("video"):
            return analyze_locally(url, prompt)
        return analyze_with_gemini(url, prompt)

    def __init__(self, *args, **kwargs):
        self.is_initialized = False
        # L'agente deve sapere se può fare domande sull'audio
        if use_local("video"):
            self.description += " It sees the images and knows what is said."
        else:
            self.description += " It hears the audio of YouTube videos only."
