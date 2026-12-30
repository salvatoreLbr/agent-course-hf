"""Tests of the log report, without network or models."""

import json

import pytest

from src.parse_log import main

ENTRIES = [
    {"task": "What is 6 x 7?", "task_images": None},
    {
        "plan": "Multiply the numbers",
        "timing": {"duration": 5},
        "token_usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
    },
    {
        "step_number": 1,
        "code_action": "print(x)",
        "error": {"type": "NameError", "message": "x is not defined"},
        "timing": {"duration": 60},
        "token_usage": {"input_tokens": 20, "output_tokens": 5, "total_tokens": 25},
    },
    {
        "step_number": 2,
        "code_action": "final_answer(42)",
        "action_output": "42",
        "is_final_answer": True,
        "timing": {"duration": 7},
    },
]


def test_report_contents(tmp_path):
    log_path = tmp_path / "log.json"
    log_path.write_text(json.dumps(ENTRIES))
    main(log_path)
    report = (tmp_path / "log_report.md").read_text(encoding="utf-8")
    for expected in (
        "What is 6 x 7?",
        "Multiply the numbers",
        "x is not defined",
        "final_answer(42)",
        "**Execution steps:** 2 (with errors: 1)",
        "**Total time:** 1m 12s",
        "input 30 · output 10 · total 40",
        "**Final answer:** 42",
    ):
        assert expected in report


def test_log_must_be_a_list(tmp_path):
    log_path = tmp_path / "log.json"
    log_path.write_text("{}")
    with pytest.raises(ValueError):
        main(log_path)
