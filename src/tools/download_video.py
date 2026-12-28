from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import yt_dlp


def extract_frames(
    video_path: Path,
    seconds_to_frame: int = 90,
    max_frames: int | None = None,
    max_width: int | None = None,
) -> list[bytes]:
    """
    Estrae un fotogramma JPEG ogni `seconds_to_frame` fotogrammi (90 = 3 secondi a
    30fps). Con `max_frames` allarga l'intervallo quanto serve a coprire tutto il video.
    """
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise RuntimeError("OpenCV could not open the downloaded video")

        step = seconds_to_frame
        if max_frames:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            step = max(step, -(-total // max_frames))

        frames = []
        count = 0
        while max_frames is None or len(frames) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if count % step == 0:
                height, width = frame.shape[:2]
                if max_width and width > max_width:
                    size = (max_width, round(height * max_width / width))
                    frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                _, buffer = cv2.imencode(".jpg", frame)
                frames.append(buffer.tobytes())
            count += 1
    finally:
        cap.release()

    if not frames:
        raise RuntimeError("No frames extracted from the video")
    return frames


def download_video(
    url: str,
    seconds_to_frame: int = 90,
    max_frames: int | None = None,
    max_width: int | None = None,
) -> tuple[str, list[bytes]]:
    ydl_opts = {
        # Solo video: l'audio non viene usato e unirlo richiederebbe ffmpeg
        "format": "bv*[vcodec^=avc1][ext=mp4][height<=720]/b*[vcodec^=avc1][ext=mp4]",
        "quiet": True,
        "noprogress": True,
        "noplaylist": True,
        "retries": 3,
        "fragment_retries": 3,
        # YouTube richiede un runtime JavaScript; yt-dlp di default usa solo deno
        "js_runtimes": {"deno": {}, "node": {}},
    }
    try:
        # Cartella temporanea: un download fallito non lascia file riusati dal successivo
        with TemporaryDirectory() as tmp_dir:
            video_path = Path(tmp_dir) / "video.mp4"
            with yt_dlp.YoutubeDL({**ydl_opts, "outtmpl": str(video_path)}) as ydl:
                ydl.download([url])
            frames = extract_frames(video_path, seconds_to_frame, max_frames, max_width)
    except Exception as e:
        print(f"Exception in download video: {e}")
        return f"Video at {url} NOT downloaded due to following error: {e}", []

    return f"Video at {url} downloaded and divide it in frames", frames
