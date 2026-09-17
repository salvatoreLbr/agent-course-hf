from src.tools.video_analysis import AnalyzeVideo


def test_analyze_video():
    analyze_video = AnalyzeVideo()
    max_species_count = analyze_video.forward(
        url="https://www.youtube.com/watch?v=L1vXCYZAYYM",
        prompt="Identify and count the number of different bird species visible on camera simultaneously. Return the highest count observed.",
    )
    print(
        f"The highest number of bird species on camera simultaneously is: {max_species_count}"
    )


if __name__ == "__main__":
    test_analyze_video()
