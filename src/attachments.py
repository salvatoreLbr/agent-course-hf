import os
import shutil
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import GatedRepoError

API_URL = "https://agents-course-unit4-scoring.hf.space"
DATASET_ID = "gaia-benchmark/GAIA"
DATASET_FOLDER = "2023/validation"
# In a git-ignored folder: the GAIA terms forbid republishing the files
ATTACHMENTS_DIR = Path("reasoning_files/attachments")

TOOL_BY_SUFFIX = {
    **dict.fromkeys((".png", ".jpg", ".jpeg", ".webp", ".bmp"), "analyze_image"),
    **dict.fromkeys((".mp3", ".wav", ".m4a", ".flac", ".ogg"), "analyze_audio"),
    **dict.fromkeys((".xlsx", ".csv", ".tsv"), "read_table"),
}


class AttachmentError(RuntimeError):
    """The file is not available: the question cannot be answered without it."""


def fetch_attachment(task_id: str, file_name: str) -> Path:
    """
    Download the attachment from the course server or, if missing, from the GAIA dataset.
    Raises AttachmentError if neither has it, so the caller can skip the question.
    """
    file_name = Path(file_name).name  # the name comes from the network: drop any path
    path = ATTACHMENTS_DIR / file_name
    if path.exists():
        return path

    ATTACHMENTS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{file_name}.part")
    try:
        response = requests.get(f"{API_URL}/files/{task_id}", timeout=30)
        response.raise_for_status()
        tmp_path.write_bytes(response.content)
    except requests.exceptions.RequestException as course_error:
        try:
            cached = hf_hub_download(
                DATASET_ID,
                f"{DATASET_FOLDER}/{file_name}",
                repo_type="dataset",
                token=os.getenv("HF_TOKEN") or None,
            )
        except GatedRepoError as e:
            raise AttachmentError(
                f"{file_name} not available: accept the conditions on "
                f"https://huggingface.co/datasets/{DATASET_ID} with your account"
            ) from e
        except Exception as e:
            raise AttachmentError(
                f"{file_name} not available: {course_error}; {e}"
            ) from e
        shutil.copyfile(cached, tmp_path)
    tmp_path.replace(path)
    return path


def describe_attachment(path: Path) -> str:
    tool = TOOL_BY_SUFFIX.get(path.suffix.lower(), "read_file")
    return f"[Attached file: '{path}'. Read it with the tool {tool}]"
