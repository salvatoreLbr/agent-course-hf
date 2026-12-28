"""Test del tool video senza rete né modelli."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.tools import video_analysis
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
    assert len(extract_frames(video)) == 4
    frames = extract_frames(video, seconds_to_frame=10, max_frames=7, max_width=320)
    assert len(frames) == 7
    image = cv2.imdecode(np.frombuffer(frames[-1], np.uint8), cv2.IMREAD_COLOR)
    assert image.shape == (180, 320, 3)
    assert image.mean() > 200  # l'ultimo fotogramma viene dalla fine del video


@pytest.mark.parametrize(
    "backend, key, expected",
    [
        ("", "", "local"),
        ("", "k", "gemini"),
        ("local", "k", "local"),
        ("Gemini", "", "gemini"),
    ],
)
def test_backend_routing(monkeypatch, backend, key, expected):
    monkeypatch.setenv("VIDEO_BACKEND", backend)
    monkeypatch.setenv("GOOGLE_API_KEY", key)
    monkeypatch.setattr(video_analysis, "download_video", lambda **k: ("ok", [b"x"]))
    monkeypatch.setattr(video_analysis, "ask_local", lambda f, p: "local")
    monkeypatch.setattr(video_analysis, "ask_gemini", lambda f, p: "gemini")
    assert video_analysis.AnalyzeVideo().forward("url", "question") == expected


def test_unknown_backend_is_rejected(monkeypatch):
    monkeypatch.setenv("VIDEO_BACKEND", "typo")
    with pytest.raises(ValueError):
        video_analysis.get_video_backend()


def test_empty_local_answer_is_an_error(monkeypatch):
    choice = SimpleNamespace(
        message=SimpleNamespace(content=""), finish_reason="length"
    )
    monkeypatch.setattr(
        video_analysis.litellm,
        "completion",
        lambda **k: SimpleNamespace(choices=[choice]),
    )
    with pytest.raises(RuntimeError, match="length"):
        video_analysis.ask_local([b"x"], "question")
