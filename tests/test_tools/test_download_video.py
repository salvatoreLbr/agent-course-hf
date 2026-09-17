from src.tools.download_video import download_video


def test_download_video():
    url = "https://www.youtube.com/watch?v=L1vXCYZAYYM"
    res, _ = download_video(url=url)
    assert res == f"Video at {url} downloaded and divide it in frames", (
        "Error in download_video"
    )


if __name__ == "__main__":
    test_download_video()
