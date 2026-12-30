import pytest

from src.tools.video_analysis import AnalyzeVideo


@pytest.mark.integration
def test_analyze_video():
    answer = AnalyzeVideo().forward(
        url="https://www.youtube.com/watch?v=L1vXCYZAYYM",
        prompt="Which kind of animal is the subject of this video? Reply with one word.",
    )
    assert "bird" in answer.lower() or "penguin" in answer.lower()
