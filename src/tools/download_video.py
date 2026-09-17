import os
import cv2
import yt_dlp
from pathlib import Path


def download_video(url: str, seconds_to_frame: int = 90) -> tuple[str, list[bytes]]:
    # 1. Download del video usando yt-dlp
    ydl_opts = {
        "format": "bv*[vcodec^=avc1][ext=mp4]+ba[ext=m4a]/b*[vcodec^=avc1][ext=mp4]",
        "outtmpl": "temp_video.mp4",
        "quiet": True,
        "noplaylist": True,
        "retries": 3,
        "fragment_retries": 3,
        "merge_output_format": "mp4",
        "extractor_args": {
            "youtube": {
                "player_client": ["web_embedded"],
            },
        },
    }
    frames = []
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])

        #: Check download
        if not Path(os.getcwd()).joinpath("temp_video.mp4").exists():
            raise Exception("Video not dowloaded")

        # 2. Extract frames
        cap = cv2.VideoCapture("temp_video.mp4")
        if not cap.isOpened():
            raise Exception("OpenCV could not open the downloaded video")

        count = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Campionamento: estrae 1 frame ogni 60 (es. 1 frame ogni 2 secondi a 30fps)
            if count % seconds_to_frame == 0:
                _, buffer = cv2.imencode(".jpg", frame)
                frames.append(buffer.tobytes())
            count += 1
        cap.release()
        res = f"Video at {url} downloaded and divide it in frames"
        # Pulizia: elimina il file temporaneo
        if os.path.exists("temp_video.mp4"):
            os.remove("temp_video.mp4")
    except Exception as e:
        print(f"Exception ind download video: {e.args[0]}")
        res = f"Video at {url} NOT downloaded due to following error: {e.args[0]}"

    return res, frames
