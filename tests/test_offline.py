"""Tests without network or models: log, cache, answer format and submission."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src import answer_cache, basic_agent

# Locally, Gradio already requires the HF login when the app is imported
with patch("gradio.routes.attach_oauth"):
    from src import app


class FakeStep:
    def dict(self):
        return {"step_number": 1, "action_output": "42"}


class FakeRunner:
    def __init__(self, result=" 42 "):
        self.result = result
        self.memory = SimpleNamespace(steps=[FakeStep()])

    def run(self, question):
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


@pytest.fixture
def agent(tmp_path, monkeypatch):
    monkeypatch.setattr(basic_agent, "REASONING_DIR", tmp_path / "logs")
    agent = basic_agent.BasicAgent(cloud_model=False)
    agent.real_agent = agent.agent
    agent.reviewer = None  # the reviewer is tested in test_reviewer.py
    agent.agent = FakeRunner()
    return agent


def test_configuration(agent):
    real = agent.real_agent
    assert real.max_steps == basic_agent.MAX_STEPS
    assert real.planning_interval == basic_agent.PLANNING_INTERVAL
    assert basic_agent.ANSWER_INSTRUCTIONS in real.system_prompt
    fallback_prompt = real.prompt_templates["final_answer"]["post_messages"]
    assert basic_agent.ANSWER_INSTRUCTIONS in fallback_prompt
    assert basic_agent.RESEARCH_INSTRUCTIONS in real.system_prompt
    for name in ("initial_plan", "update_plan_post_messages"):
        assert basic_agent.PLANNING_RULES in real.prompt_templates["planning"][name]


def test_one_log_per_question(agent, tmp_path):
    assert agent("a") == "42"
    assert agent("b") == "42"
    assert len(list((tmp_path / "logs").glob("*.json"))) == 2
    assert len(list((tmp_path / "logs").glob("*_report.md"))) == 2


def test_log_failure_keeps_answer(agent, monkeypatch):
    def broken(_):
        raise RuntimeError("disk")

    monkeypatch.setattr(basic_agent, "main", broken)
    assert agent("a") == "42"


def test_agent_error_is_logged_and_raised(agent, tmp_path):
    agent.agent = FakeRunner(ValueError())
    with pytest.raises(ValueError):
        agent("a")
    assert len(list((tmp_path / "logs").glob("*.json"))) == 1


@pytest.mark.parametrize(
    "result", [None, [{"type": "text", "text": f"{basic_agent.FALLBACK_ERROR}: 503"}]]
)
def test_missing_answer_is_an_error(agent, result):
    agent.agent = FakeRunner(result)
    with pytest.raises(RuntimeError):
        agent("a")


def test_corrupt_cache_is_ignored(tmp_path):
    path = tmp_path / "cache.json"
    path.write_text("{oops")
    assert answer_cache.load_answers(path) == {}


def test_only_failed_questions_are_rerun(tmp_path, monkeypatch):
    path = tmp_path / "cache.json"
    monkeypatch.setattr(app, "load_answers", lambda: answer_cache.load_answers(path))
    monkeypatch.setattr(
        app, "save_answers", lambda a: answer_cache.save_answers(a, path)
    )
    calls, submitted, failing = [], [], {"q2"}

    def fake_agent(question, file_path=None):
        calls.append(question)
        if question in failing:
            raise RuntimeError("overloaded")
        return f"answer {question}"

    def response(data):
        return SimpleNamespace(json=lambda: data, raise_for_status=lambda: None)

    questions = [{"task_id": f"t{i}", "question": f"q{i}"} for i in (1, 2)]
    monkeypatch.setattr(app, "BasicAgent", lambda: fake_agent)
    monkeypatch.setattr(app.requests, "get", lambda *a, **k: response(questions))
    monkeypatch.setattr(
        app.requests,
        "post",
        lambda *a, json, **k: submitted.append(json["answers"]) or response({}),
    )
    profile = SimpleNamespace(username="tester")

    app.run_and_submit_all(True, profile)
    assert json.loads(path.read_text()) == {"t1": "answer q1"}
    assert len(submitted[0]) == 1

    failing.clear()
    app.run_and_submit_all(True, profile)
    assert calls == ["q1", "q2", "q2"]
    assert len(submitted[1]) == 2

    app.run_and_submit_all(False, profile)
    assert calls[3:] == ["q1", "q2"]


@pytest.mark.parametrize(
    "value, expected", [(None, False), ("local", False), ("HF", True)]
)
def test_backend_selection(monkeypatch, value, expected):
    monkeypatch.delenv("AGENT_BACKEND", raising=False)
    if value is not None:
        monkeypatch.setenv("AGENT_BACKEND", value)
    assert basic_agent.use_cloud_model() is expected


def test_unknown_backend_is_rejected(monkeypatch):
    monkeypatch.setenv("AGENT_BACKEND", "typo")
    with pytest.raises(ValueError):
        basic_agent.use_cloud_model()


def test_local_model_applies_stop_only_to_the_answer(agent, monkeypatch):
    received = {}

    def fake_generate(self, messages, stop_sequences=None, **kwargs):
        received["stop"] = stop_sequences
        return SimpleNamespace(content="Thought: x <code>1</code> Observation: y")

    monkeypatch.setattr(basic_agent.LiteLLMModel, "generate", fake_generate)
    stops = ["Observation:", "</code>"]
    message = agent.real_agent.model.generate([], stop_sequences=stops)
    assert received["stop"] is None
    assert message.content == "Thought: x <code>1"


def test_local_model_skips_reasoning_only_for_plans(agent, monkeypatch):
    received = []

    def fake_generate(self, messages, stop_sequences=None, **kwargs):
        received.append(kwargs)
        return SimpleNamespace(content="text")

    monkeypatch.setattr(basic_agent.LiteLLMModel, "generate", fake_generate)
    model = agent.real_agent.model
    model.generate([], stop_sequences=["<end_plan>"])
    model.generate([], stop_sequences=["Observation:"])
    assert received == [{"extra_body": {"reasoning_effort": "none"}}, {}]
