"""Test dei tool per video, audio e immagini, senza rete né modelli."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.tools import audio_analysis, image_analysis, media_models, video_analysis
from src.tools.download_video import extract_frames


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "video.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 360))
    for i in range(300):
        writer.write(np.full((360, 640, 3), i * 255 // 299, dtype=np.uint8))
    writer.release()
    return path


def test_frame_sampling(video):
    assert [round(t) for t, _ in extract_frames(video)] == [0, 3, 6, 9]
    frames = extract_frames(video, seconds_to_frame=10, max_frames=7, max_width=320)
    assert len(frames) == 7
    image = cv2.imdecode(np.frombuffer(frames[-1][1], np.uint8), cv2.IMREAD_COLOR)
    assert image.shape == (180, 320, 3)
    assert image.mean() > 200  # l'ultimo fotogramma viene dalla fine del video


def test_video_without_audio_track_has_empty_transcript(video):
    assert media_models.transcribe(video) == ""


@pytest.mark.parametrize("tool", ["video", "audio", "image"])
@pytest.mark.parametrize(
    "backend, key, local",
    [("", "", True), ("", "k", False), ("local", "k", True), ("Gemini", "", False)],
)
def test_backend_selection(monkeypatch, tool, backend, key, local):
    monkeypatch.setenv(f"{tool.upper()}_BACKEND", backend)
    monkeypatch.setenv("GOOGLE_API_KEY", key)
    assert media_models.use_local(tool) is local


def test_unknown_backend_is_rejected(monkeypatch):
    monkeypatch.setenv("VIDEO_BACKEND", "typo")
    with pytest.raises(ValueError):
        media_models.use_local("video")


def reply_with(monkeypatch, *answers):
    """Modello locale finto: restituisce le risposte in ordine e registra le opzioni."""
    options = []

    def completion(**kwargs):
        options.append(kwargs["extra_body"])
        message = SimpleNamespace(content=answers[len(options) - 1])
        choice = SimpleNamespace(message=message, finish_reason="length")
        return SimpleNamespace(choices=[choice])

    monkeypatch.setattr(media_models.litellm, "completion", completion)
    return options


def test_empty_local_answer_is_retried_without_reasoning(monkeypatch):
    options = reply_with(monkeypatch, "", "ok")
    assert media_models.ask_local([]).startswith("ok\n[Answer cut")
    assert options == [{}, media_models.NO_REASONING]


def test_empty_local_answer_is_an_error(monkeypatch):
    options = reply_with(monkeypatch, "", "")
    with pytest.raises(RuntimeError, match="length"):
        media_models.ask_local([])
    assert len(options) == 2


def test_local_images_skip_reasoning(monkeypatch, tmp_path):
    path = tmp_path / "a.png"
    cv2.imwrite(str(path), np.zeros((10, 10, 3), np.uint8))
    monkeypatch.setenv("IMAGE_BACKEND", "local")
    options = reply_with(monkeypatch, "black")
    assert (
        image_analysis.AnalyzeImage().forward(str(path), "color?").startswith("black")
    )
    assert options == [media_models.NO_REASONING]


def test_local_video_sends_frames_and_transcript(monkeypatch, video):
    monkeypatch.setenv("VIDEO_BACKEND", "local")
    monkeypatch.setattr(
        video_analysis, "download_video", lambda *a, **k: (video, video)
    )
    monkeypatch.setattr(video_analysis, "transcribe", lambda path: "[0s-1s] hello")
    monkeypatch.setattr(video_analysis, "ask_local", lambda content: content)
    tool = video_analysis.AnalyzeVideo()
    content = tool.forward("https://youtu.be/abc", "who speaks?")
    assert sum(part["type"] == "image_url" for part in content) == 4
    assert "hello" in content[-1]["text"]
    assert "who speaks?" in content[-1]["text"]


def test_gemini_reads_youtube_directly(monkeypatch):
    monkeypatch.setenv("VIDEO_BACKEND", "gemini")
    monkeypatch.setattr(
        video_analysis, "download_video", lambda *a, **k: pytest.fail("downloaded")
    )
    monkeypatch.setattr(video_analysis, "ask_gemini", lambda parts, prompt: parts)
    parts = video_analysis.AnalyzeVideo().forward("https://youtu.be/abc", "question")
    assert parts[0].file_data.file_uri == "https://www.youtube.com/watch?v=abc"


def test_audio_backends(monkeypatch, tmp_path):
    path = tmp_path / "a.wav"
    path.write_bytes(b"x")
    monkeypatch.setattr(audio_analysis, "transcribe", lambda path: "hello")
    monkeypatch.setattr(audio_analysis, "ask_gemini", lambda parts, prompt: parts)
    monkeypatch.setenv("AUDIO_BACKEND", "local")
    tool = audio_analysis.AnalyzeAudio()
    assert "Transcribe" in tool.description
    assert tool.forward(str(path), "question") == "Transcript:\nhello"
    monkeypatch.setenv("AUDIO_BACKEND", "gemini")
    parts = audio_analysis.AnalyzeAudio().forward(str(path), "question")
    assert "wav" in parts[0].inline_data.mime_type


def test_image_is_sent_as_png(monkeypatch, tmp_path):
    path = tmp_path / "a.jpg"
    cv2.imwrite(str(path), np.zeros((100, 3000, 3), np.uint8))
    monkeypatch.setenv("IMAGE_BACKEND", "gemini")
    monkeypatch.setattr(image_analysis, "ask_gemini", lambda parts, prompt: parts)
    blob = image_analysis.AnalyzeImage().forward(str(path), "question")[0].inline_data
    assert blob.mime_type == "image/png"
    image = cv2.imdecode(np.frombuffer(blob.data, np.uint8), cv2.IMREAD_COLOR)
    assert image.shape[1] == image_analysis.MAX_IMAGE_SIDE


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://www.youtube.com/watch?v=abc&t=10s", "abc"),
        ("https://m.youtube.com/watch?list=x&v=abc", "abc"),
        ("https://youtu.be/abc?si=x", "abc"),
        ("https://www.youtube.com/shorts/abc", "abc"),
        ("https://www.youtube.com/@channel", None),
        ("https://notyoutube.com/watch?v=abc", None),
        ("https://example.com/video.mp4", None),
    ],
)
def test_youtube_watch_url(url, expected):
    result = expected and f"https://www.youtube.com/watch?v={expected}"
    assert video_analysis.youtube_watch_url(url) == result
