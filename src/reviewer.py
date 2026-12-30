"""
Agent reviewer: examines the question, steps in when the agent is stuck and checks the
answer. Every check starts from scratch, without the agent's history: otherwise the
reviewer would also inherit its wrong beliefs.
"""

import ast
import logging
import os
import re
from collections.abc import Callable

logger = logging.getLogger(__name__)

MAX_ADVICE = 2
MAX_REJECTIONS = 1
MAX_REPEATED_SEARCHES = 2
MAX_FAILED_STEPS = 3
MIN_SIMILARITY = 0.6
MAX_EVIDENCE_CHARS = 16000

QUESTION_PROMPT = """You review a question before a research assistant answers it. Do not answer it. Your only goal is to stop the assistant from settling too early on one reading of the question.

Look for expressions that could refer to different things in the real world, so that a search based on one meaning would miss the other. For each, write one line: the expression, then all the different things it could refer to, as alternatives to check.

Never define terms that are clear, never narrow the question, never add exclusions or conditions that it does not state. If nothing is truly ambiguous, reply only "NONE". At most 80 words.

Question:
{question}"""

ADVICE_PROMPT = """A research assistant is stuck on the question below. You have not seen its reasoning, only the actions it tried: none of them led to the answer.

Question:
{question}

Possible readings of the question:
{notes}

Actions already tried:
{calls}

What assumption do these actions share, and could it be wrong? Suggest a different approach, in at most 100 words: which other reading of the question to follow, and the next two actions to try. Do not suggest actions similar to those already tried, and never claim that something does or does not exist: you cannot verify it, so turn it into something to check."""

ANSWER_PROMPT = """Check the answer that a research assistant gives to a question. Judge only from the evidence below, which is what its tools returned.

Question:
{question}

Possible readings of the question:
{notes}

Evidence:
{evidence}

Proposed answer: {answer}

Reject the answer only if you can name a definite problem: the evidence contradicts it, a fact it needs appears nowhere in the evidence, or its form is not the one requested. If the question can be solved by reasoning alone, evidence is not needed: check the reasoning.
Reply with one line: "ACCEPT" or "REJECT: " followed by the problem and what to check."""


def extract_calls(code: str | None) -> list[tuple[str, tuple]]:
    """Find the calls with constant arguments in the code: (function, arguments)."""
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return []
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            values = [*node.args, *(k.value for k in node.keywords)]
            args = tuple(v.value for v in values if isinstance(v, ast.Constant))
            if args and node.func.id not in ("print", "final_answer"):
                calls.append((node.func.id, args))
    return calls


def is_repeated(call: tuple[str, tuple], previous: list[tuple[str, tuple]]) -> bool:
    """
    A search is repeated if it shares most of its words with a previous one; other calls
    only if identical, because reading another page is legitimate.
    """
    if call in previous:
        return True
    name, args = call
    if not name.endswith("_search"):
        return False
    words = set(re.findall(r"\w+", str(args[0]).lower()))
    for other_name, other_args in previous:
        if other_name == name:
            other = set(re.findall(r"\w+", str(other_args[0]).lower()))
            if len(words & other) >= MIN_SIMILARITY * len(words | other):
                return True
    return False


def reviewer_enabled() -> bool:
    """Read REVIEWER: "on" (default) or "off", useful to compare results."""
    value = os.getenv("REVIEWER", "on").strip().lower()
    if value not in ("on", "off"):
        raise ValueError(f"REVIEWER must be 'on' or 'off', got {value!r}")
    return value == "on"


class Reviewer:
    def __init__(self, ask: Callable[[str, bool], str]):
        """`ask(prompt, think)` queries the model, with or without reasoning."""
        self.ask = ask
        self.reset("")

    def reset(self, question: str) -> None:
        self.question = question
        self.notes = ""
        self.calls: list[tuple[str, tuple]] = []
        self.tried: list[str] = []
        self.repeated = 0
        self.failed = 0
        self.advice_given = 0
        self.rejections = 0

    def _ask(self, prompt: str, think: bool) -> str:
        """If the reviewer does not reply, the agent goes on as if it were not there."""
        try:
            return self.ask(prompt, think).strip()
        except Exception as e:
            logger.warning("Reviewer not available: %s", e)
            return ""

    def review_question(self, question: str) -> str:
        """Return the task for the agent: the question with the reviewer's notes."""
        self.reset(question)
        self.notes = self._ask(QUESTION_PROMPT.format(question=question), think=True)
        if re.match(r"\W*NONE\b", self.notes):
            self.notes = ""
        if not self.notes:
            return question
        return (
            f"{question}\n\n[Reviewer notes on how to read the question. They are not "
            f"facts about its subject]\n{self.notes}"
        )

    def stuck_reason(self, step_number: int, max_steps: int) -> str | None:
        if self.repeated >= MAX_REPEATED_SEARCHES:
            return "repeated actions"
        if self.failed >= MAX_FAILED_STEPS:
            return "repeated errors"
        if not self.advice_given and step_number >= max_steps * 2 // 3:
            return "running out of steps"
        return None

    def review_step(self, step, agent) -> None:
        """smolagents callback, called before the step enters the memory."""
        if step.is_final_answer:
            return
        for call in extract_calls(step.code_action):
            name, args = call
            outcome = "failed" if step.error else "done"
            self.tried.append(f"- {name}({', '.join(map(repr, args))}): {outcome}")
            # Redoing a call after fixing the code is not a repetition
            if not step.error:
                self.repeated += is_repeated(call, self.calls)
                self.calls.append(call)
        self.failed += step.error is not None

        reason = self.stuck_reason(step.step_number, agent.max_steps)
        # At the last step there is no room left to follow the advice
        if (
            not reason
            or self.advice_given >= MAX_ADVICE
            or step.step_number >= agent.max_steps
        ):
            return
        advice = self._ask(
            ADVICE_PROMPT.format(
                question=self.question,
                notes=self.notes or "(none)",
                calls="\n".join(self.tried) or "(none)",
            ),
            think=True,
        )
        self.advice_given += 1
        self.repeated = self.failed = 0
        if advice:
            logger.info("Reviewer advice (%s): %s", reason, advice)
            note = f"[Reviewer: you are stuck ({reason}). Change approach]\n{advice}"
            step.observations = f"{step.observations or ''}\n\n{note}".strip()

    def review_answer(self, answer, memory, agent=None) -> bool:
        """smolagents final check: raising an exception rejects the answer."""
        if self.rejections >= MAX_REJECTIONS:
            return True
        observations = [getattr(s, "observations", None) or "" for s in memory.steps]
        evidence = "\n---\n".join(o for o in observations if o)[-MAX_EVIDENCE_CHARS:]
        verdict = self._ask(
            ANSWER_PROMPT.format(
                question=self.question,
                notes=self.notes or "(none)",
                evidence=evidence or "(none)",
                answer=answer,
            ),
            think=True,
        )
        logger.info("Reviewer verdict on %r: %s", answer, verdict)
        rejected = re.search(r"^\W*REJECT\W*(.*)", verdict, re.MULTILINE | re.DOTALL)
        if rejected:
            self.rejections += 1
            raise ValueError(f"the reviewer rejected {answer!r}: {rejected[1]}")
        return True
