"""
Converts the JSON log of a smolagents agent into a readable Markdown report with:

- a summary with the totals (tokens, time, number of steps, outcome)
- the original task
- the planning phases (facts survey and plan)
- the execution steps: thought, executed code, observations, errors
- tokens and duration of every step

The report is saved next to the log, as <log name>_report.md.
"""

import json
import logging
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Formatting helpers
# --------------------------------------------------------------------------


def fmt_duration(seconds):
    """Convert seconds to a readable string (e.g. 9m 12s)."""
    if seconds is None:
        return "n/a"
    seconds = float(seconds)
    m, s = divmod(int(round(seconds)), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h {m}m {s}s"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"


def fmt_tokens(token_usage):
    """Format the token_usage dictionary as a compact line."""
    if not token_usage:
        return "n/a"
    inp = token_usage.get("input_tokens", "-")
    out = token_usage.get("output_tokens", "-")
    tot = token_usage.get("total_tokens", "-")
    return f"input: {inp} · output: {out} · total: {tot}"


def code_block(text, lang=""):
    """Wrap a text in a Markdown code block, handling backticks."""
    if text is None:
        return ""
    fence = "```"
    # If the text already contains ```, use a longer fence
    while fence in text:
        fence += "`"
    return f"{fence}{lang}\n{text.strip()}\n{fence}"


def split_thought_and_code(model_output):
    """
    Split the raw model output into thought and code, looking for the first ```...``` or
    <code>...</code> block. Return (thought, code), each None if missing.
    """
    if not model_output:
        return None, None

    text = model_output

    # Case 1: Markdown fence ```python ... ```
    if "```" in text:
        before, _, rest = text.partition("```")
        thought = before.strip()
        # drop the language specifier, if any (e.g. "python\n")
        code_part = rest.split("```", 1)[0]
        code_part = code_part.split("\n", 1)[1] if "\n" in code_part else code_part
        return (thought or None), code_part.strip() or None

    # Case 2: <code>...</code>
    if "<code>" in text:
        before, _, rest = text.partition("<code>")
        thought = before.strip()
        code_part = rest.split("</code>", 1)[0]
        return (thought or None), code_part.strip() or None

    # No code block found: everything is thought
    return text.strip(), None


# --------------------------------------------------------------------------
# Classification of the log entries
# --------------------------------------------------------------------------


def classify_entry(entry):
    """
    Return the type of a log entry:
    - 'task'       -> first entry, with the task to solve
    - 'planning'   -> facts survey and plan (has 'plan', not 'step_number')
    - 'execution'  -> execution step (has 'step_number')
    - 'unknown'    -> anything else
    """
    if "task" in entry and "task_images" in entry and "step_number" not in entry:
        return "task"
    if "step_number" in entry:
        return "execution"
    if "plan" in entry:
        return "planning"
    return "unknown"


# --------------------------------------------------------------------------
# Markdown sections
# --------------------------------------------------------------------------


def render_task(entry, index):
    lines = ["## 🎯 Task", ""]
    lines.append(entry.get("task", "n/a"))
    lines.append("")
    return "\n".join(lines)


def render_planning(entry, index, counter):
    title = f"## 🧭 Planning #{counter}"
    lines = [title, ""]

    timing = entry.get("timing") or {}
    tokens = entry.get("token_usage") or {}

    lines.append(f"- **Duration:** {fmt_duration(timing.get('duration'))}")
    lines.append(f"- **Token:** {fmt_tokens(tokens)}")
    lines.append("")

    plan_text = entry.get("plan")
    if plan_text:
        lines.append(
            "<details><summary>Facts survey &amp; full plan (click to expand)</summary>"
        )
        lines.append("")
        lines.append(plan_text)
        lines.append("")
        lines.append("</details>")
    lines.append("")
    return "\n".join(lines)


def render_execution(entry, index):
    step_num = entry.get("step_number", index)
    is_final = entry.get("is_final_answer")
    error = entry.get("error")

    if is_final:
        status_badge = "✅ Final answer"
    elif error:
        status_badge = "❌ Error"
    elif entry.get("code_action") is None and not entry.get("tool_calls"):
        status_badge = "⚪ No action (empty step)"
    else:
        status_badge = "▶️ Executed"

    lines = [f"## 🔧 Step {step_num} — {status_badge}", ""]

    timing = entry.get("timing") or {}
    tokens = entry.get("token_usage") or {}
    lines.append(f"- **Duration:** {fmt_duration(timing.get('duration'))}")
    lines.append(f"- **Token:** {fmt_tokens(tokens)}")
    lines.append("")

    # Thought and code, if any, extracted from the model output
    model_output = entry.get("model_output")
    thought, inline_code = split_thought_and_code(model_output)

    if thought:
        lines.append("**💭 Thought:**")
        lines.append("")
        lines.append(thought)
        lines.append("")

    # Code actually executed ('code_action' is more reliable than the tool calls,
    # because the agent's parser has already cleaned it)
    code_to_show = entry.get("code_action") or inline_code
    if code_to_show:
        lines.append("**🐍 Executed code:**")
        lines.append("")
        lines.append(code_block(code_to_show, "python"))
        lines.append("")

    # Raw tool calls (name and id), useful if they differ from code_action
    tool_calls = entry.get("tool_calls") or []
    if tool_calls:
        names = ", ".join(
            f"`{tc.get('function', {}).get('name', '?')}` (id: {tc.get('id', '?')})"
            for tc in tool_calls
        )
        lines.append(f"**🛠️ Tools called:** {names}")
        lines.append("")

    # Observations (output printed during execution)
    observations = entry.get("observations")
    if observations:
        lines.append("**👁️ Observation:**")
        lines.append("")
        lines.append(code_block(observations))
        lines.append("")

    # Errors
    if error:
        err_type = error.get("type", "Error")
        err_msg = error.get("message", "")
        lines.append(f"**❌ Error ({err_type}):**")
        lines.append("")
        lines.append(code_block(err_msg))
        lines.append("")

    # Final output, if any
    action_output = entry.get("action_output")
    if action_output is not None:
        lines.append("**📤 Action output:**")
        lines.append("")
        lines.append(code_block(str(action_output)))
        lines.append("")

    lines.append("---")
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------


def render_summary(entries):
    lines = ["## 📊 Summary", ""]

    total_in, total_out, total_tot = 0, 0, 0
    total_time = 0.0
    n_planning, n_execution, n_errors = 0, 0, 0
    final_answer = None

    for e in entries:
        etype = classify_entry(e)
        tokens = e.get("token_usage") or {}
        total_in += tokens.get("input_tokens") or 0
        total_out += tokens.get("output_tokens") or 0
        total_tot += tokens.get("total_tokens") or 0
        timing = e.get("timing") or {}
        total_time += timing.get("duration") or 0

        if etype == "planning":
            n_planning += 1
        elif etype == "execution":
            n_execution += 1
            if e.get("error"):
                n_errors += 1
            if e.get("is_final_answer"):
                final_answer = e.get("action_output")

    lines.append(f"- **Planning phases:** {n_planning}")
    lines.append(f"- **Execution steps:** {n_execution} (with errors: {n_errors})")
    lines.append(f"- **Total time:** {fmt_duration(total_time)}")
    lines.append(
        f"- **Total tokens:** input {total_in} · output {total_out} · total {total_tot}"
    )
    if final_answer is not None:
        lines.append(f"- **Final answer:** {final_answer}")
    else:
        lines.append("- **Final answer:** not reached in this log")
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def build_report(entries, source_name):
    parts = []
    parts.append("# smolagents run report")
    parts.append("")
    parts.append(
        f"*Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} from `{source_name}`*"
    )
    parts.append("")
    parts.append("---")
    parts.append("")

    planning_counter = 0

    # Summary at the top, for a quick read
    parts.append(render_summary(entries))
    parts.append("---")
    parts.append("")

    for i, entry in enumerate(entries):
        etype = classify_entry(entry)
        if etype == "task":
            parts.append(render_task(entry, i))
        elif etype == "planning":
            planning_counter += 1
            parts.append(render_planning(entry, i, planning_counter))
        elif etype == "execution":
            parts.append(render_execution(entry, i))
        else:
            # Unknown entry: report it without stopping
            parts.append(f"## ⚠️ Unknown entry #{i}")
            parts.append("")
            parts.append(code_block(json.dumps(entry, indent=2, ensure_ascii=False)))
            parts.append("")

    return "\n".join(parts)


def main(input_path: Path):
    output_path = input_path.with_suffix("").with_name(input_path.stem + "_report.md")

    with open(input_path, encoding="utf-8") as f:
        entries = json.load(f)

    if not isinstance(entries, list):
        raise ValueError("The JSON file must contain a list of entries.")

    report = build_report(entries, input_path.name)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)

    logger.info("Report saved: %s", output_path)
