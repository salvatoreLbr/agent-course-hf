import json
from pathlib import Path

CACHE_PATH = Path("reasoning_files/answers_cache.json")


def load_answers(path: Path = CACHE_PATH) -> dict[str, str]:
    if not path.exists():
        return {}
    try:
        answers = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"Cache {path} illeggibile, la ignoro: {e}")
        return {}
    return answers if isinstance(answers, dict) else {}


def save_answers(answers: dict[str, str], path: Path = CACHE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Scrittura su file temporaneo: un'interruzione non corrompe la cache esistente
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(
        json.dumps(answers, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    tmp_path.replace(path)
