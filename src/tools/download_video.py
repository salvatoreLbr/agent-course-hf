from pathlib import Path

import cv2
import yt_dlp


def extract_frames(
    video_path: Path,
    seconds_to_frame: int = 90,
    max_frames: int | None = None,
    max_width: int | None = None,
) -> list[tuple[float, bytes]]:
    """
    Estrae un fotogramma ogni `seconds_to_frame` fotogrammi (90 = 3 secondi a 30fps),
    come coppie (secondo, JPEG). Con `max_frames` allarga l'intervallo quanto serve a
    coprire tutto il video.
    """
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise RuntimeError("OpenCV could not open the downloaded video")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30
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
                frames.append((count / fps, buffer.tobytes()))
            count += 1
    finally:
        cap.release()

    if not frames:
        raise RuntimeError("No frames extracted from the video")
    return frames


def download_video(
    url: str, out_dir: str | Path, with_audio: bool = False
) -> tuple[Path, Path]:
    """
    Scarica il video in `out_dir` e restituisce (file video, file con l'audio). Le due
    tracce restano separate, perché unirle richiederebbe ffmpeg. Senza una traccia
    audio a parte, il secondo percorso è quello del video.
    """
    video = (
        "bv*[vcodec^=avc1][ext=mp4][height<=720]/b*[vcodec^=avc1][ext=mp4]"
        "/bv*[height<=720]/b"
    )
    ydl_opts = {
        # La virgola scarica entrambi i formati, senza unirli
        "format": f"({video}),ba[ext=m4a]" if with_audio else video,
        "outtmpl": str(Path(out_dir) / "%(format_id)s.%(ext)s"),
        "quiet": True,
        "noprogress": True,
        "noplaylist": True,
        "retries": 3,
        "fragment_retries": 3,
        # YouTube richiede un runtime JavaScript; yt-dlp di default usa solo deno
        "js_runtimes": {"deno": {}, "node": {}},
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url)

    paths = [Path(d["filepath"]) for d in info["requested_downloads"]]
    audio = next((p for p in paths if p.suffix == ".m4a"), None)
    video_path = next(p for p in paths if p != audio)
    return video_path, audio or video_path
