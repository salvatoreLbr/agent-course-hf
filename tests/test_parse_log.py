import os
from pathlib import Path

from src.parse_log import main


def test_parse_log():
    cur_path = Path(os.getcwd())
    main(
        input_path=cur_path.joinpath(
            "reasoning_files/reasoning_2026080616431786027381.json"
        )
    )


if __name__ == "__main__":
    test_parse_log()
