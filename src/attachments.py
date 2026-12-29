import os
import shutil
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import GatedRepoError

API_URL = "https://agents-course-unit4-scoring.hf.space"
DATASET_ID = "gaia-benchmark/GAIA"
DATASET_FOLDER = "2023/validation"
# Dentro una cartella esclusa da git: le condizioni di GAIA vietano di ripubblicare i file
ATTACHMENTS_DIR = Path("reasoning_files/attachments")

TOOL_BY_SUFFIX = {
    **dict.fromkeys((".png", ".jpg", ".jpeg", ".webp", ".bmp"), "analyze_image"),
    **dict.fromkeys((".mp3", ".wav", ".m4a", ".flac", ".ogg"), "analyze_audio"),
    **dict.fromkeys((".xlsx", ".csv", ".tsv"), "read_table"),
}


class AttachmentError(RuntimeError):
    """Il file non è disponibile: senza, la domanda non ha risposta."""


def fetch_attachment(task_id: str, file_name: str) -> Path:
    """Scarica l'allegato dal server del corso o, se manca, dal dataset GAIA.
    Se il file non viene scaricato si rileva un'errore e si passa alla domanda successiva."""
    file_name = Path(file_name).name  # il nome arriva dalla rete: niente percorsi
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
