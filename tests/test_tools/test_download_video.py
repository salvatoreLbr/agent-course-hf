import pytest

from src.tools.download_video import download_video, extract_frames


@pytest.mark.integration
def test_download_video(tmp_path):
    url = "https://www.youtube.com/watch?v=L1vXCYZAYYM"
    video_path, audio_path = download_video(url, tmp_path, with_audio=True)
    assert audio_path != video_path
    assert audio_path.stat().st_size > 0
    assert len(extract_frames(video_path)) > 10
