"""Test del controllore, senza modelli."""

from types import SimpleNamespace

import pytest

from src import basic_agent
from src.reviewer import MAX_ADVICE, Reviewer, extract_calls, is_repeated

AGENT = SimpleNamespace(max_steps=12)


def make_step(number, code="", error=None, final=False):
    return SimpleNamespace(
        step_number=number,
        code_action=code,
        error=error,
        is_final_answer=final,
        observations="result",
    )


@pytest.fixture
def reviewer():
    reviewer = Reviewer(lambda prompt, think: reviewer.reply)
    reviewer.reply = "try a remake"
    return reviewer


def test_extract_calls():
    code = 'x = web_search(query="a b")\nprint(visit_webpage("u", find="c"))'
    assert extract_calls(code) == [
        ("web_search", ("a b",)),
        ("visit_webpage", ("u", "c")),
    ]
    assert extract_calls("not python (") == []


@pytest.mark.parametrize(
    "call, repeated",
    [
        (("web_search", ("dubbing obsada Ray Raymonda",)), True),
        (("web_search", ("Magda M cast",)), False),
        (("visit_webpage", ("u", 2)), False),
        (("visit_webpage", ("u", 1)), True),
    ],
)
def test_is_repeated(call, repeated):
    previous = [
        ("web_search", ("Raymonda dubbing obsada",)),
        ("visit_webpage", ("u", 1)),
    ]
    assert is_repeated(call, previous) is repeated


def test_question_notes_are_added_only_when_useful(reviewer):
    assert reviewer.review_question("who?").startswith("who?\n\n[Reviewer notes")
    for reply in ("NONE", "**NONE**", ""):
        reviewer.reply = reply
        assert reviewer.review_question("who?") == "who?"


def test_repeated_searches_trigger_advice_a_limited_number_of_times(reviewer):
    reviewer.review_question("who?")
    advised = []
    for number in range(1, 12):
        step = make_step(number, 'web_search(query="same words here")')
        reviewer.review_step(step, AGENT)
        if "try a remake" in step.observations:
            advised.append(number)
    assert advised[0] == 3
    assert len(advised) == MAX_ADVICE


def test_errors_and_long_runs_trigger_advice(reviewer):
    reviewer.review_question("who?")
    steps = [make_step(n, error="boom") for n in (1, 2, 3)]
    for step in steps:
        reviewer.review_step(step, AGENT)
    assert ["Reviewer" in s.observations for s in steps] == [False, False, True]

    reviewer.review_question("other?")
    steps = [make_step(n, f'web_search(query="{n}")') for n in range(1, 13)]
    for step in steps:
        reviewer.review_step(step, AGENT)
    advised = [s.step_number for s in steps if "Reviewer" in s.observations]
    assert advised == [8]


def test_answer_is_rejected_once(reviewer):
    memory = SimpleNamespace(steps=[make_step(1)])
    reviewer.review_question("who?")
    reviewer.reply = "ACCEPT"
    assert reviewer.review_answer("x", memory)
    reviewer.reply = "REJECT: no evidence"
    with pytest.raises(ValueError, match="no evidence"):
        reviewer.review_answer("x", memory)
    assert reviewer.review_answer("x", memory)


def test_unavailable_reviewer_does_not_block_the_agent():
    def broken(prompt, think):
        raise ConnectionError("down")

    reviewer = Reviewer(broken)
    assert reviewer.review_question("who?") == "who?"
    assert reviewer.review_answer("x", SimpleNamespace(steps=[]))


@pytest.mark.parametrize("value, enabled", [("on", True), ("off", False)])
def test_reviewer_works_inside_the_real_agent(monkeypatch, tmp_path, value, enabled):
    """Usa il vero ciclo di smolagents, con un modello finto."""
    monkeypatch.setenv("REVIEWER", value)
    monkeypatch.setattr(basic_agent, "REASONING_DIR", tmp_path)
    prompts = []

    def fake_generate(self, messages, stop_sequences=None, **kwargs):
        text = str(messages[-1].content)
        prompts.append(text)
        if "You review a question" in text:
            content = "x -> a or b"
        elif "Check the answer" in text:
            content = "REJECT: wrong" if "answer: first" in text else "ACCEPT"
        elif kwargs:
            content = "plan"
        else:
            rejected = any("the reviewer rejected" in str(m.content) for m in messages)
            answer = "second" if rejected else "first"
            content = f'Thought: ok\n<code>\nfinal_answer("{answer}")\n</code>'
        return basic_agent.ChatMessage(role="assistant", content=content)

    monkeypatch.setattr(basic_agent.LiteLLMModel, "generate", fake_generate)
    agent = basic_agent.BasicAgent(cloud_model=False)
    assert agent("question") == ("second" if enabled else "first")
    assert any("x -> a or b" in p for p in prompts) is enabled
