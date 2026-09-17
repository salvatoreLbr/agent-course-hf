#!/usr/bin/env python3
"""
parse_smolagents_log.py
========================
Converte un log JSON prodotto da un agente smolagents (Hugging Face) in un
report Markdown leggibile, che riepiloga passo-per-passo:

- Il task originale
- Le fasi di "planning" (facts survey + piano) generate dal modello
- Gli step di esecuzione: thought, codice eseguito, osservazioni, errori
- Il consumo di token (input / output / totale) per ogni chiamata al modello
- I tempi di esecuzione (durata di ogni step)
- Un riepilogo finale con i totali (token, tempo, numero di step, esito)

Uso:
    python parse_smolagents_log.py input_log.json -o report.md

Se -o non è specificato, il file di output si chiama <input>_report.md
"""

import json
from pathlib import Path
from datetime import datetime


# --------------------------------------------------------------------------
# Utility di formattazione
# --------------------------------------------------------------------------


def fmt_duration(seconds):
    """Converte secondi in una stringa leggibile (es. 9m 12s)."""
    if seconds is None:
        return "n/d"
    seconds = float(seconds)
    m, s = divmod(int(round(seconds)), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h {m}m {s}s"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"


def fmt_tokens(token_usage):
    """Formatta il dizionario token_usage in una riga compatta."""
    if not token_usage:
        return "n/d"
    inp = token_usage.get("input_tokens", "-")
    out = token_usage.get("output_tokens", "-")
    tot = token_usage.get("total_tokens", "-")
    return f"input: {inp} · output: {out} · totale: {tot}"


def code_block(text, lang=""):
    """Racchiude un testo in un blocco di codice Markdown, gestendo i backtick."""
    if text is None:
        return ""
    fence = "```"
    # Se il testo contiene già ``` alziamo il numero di backtick della fence
    while fence in text:
        fence += "`"
    return f"{fence}{lang}\n{text.strip()}\n{fence}"


def split_thought_and_code(model_output):
    """
    Separa, dal testo grezzo del modello, la parte di 'Thought' (ragionamento)
    da quella di codice, individuando il primo blocco ```...``` o <code>...</code>.
    Ritorna (thought_text, code_text_o_None).
    """
    if not model_output:
        return None, None

    text = model_output

    # Caso 1: fence markdown ```python ... ```
    if "```" in text:
        before, _, rest = text.partition("```")
        thought = before.strip()
        # rimuove eventuale specificatore di linguaggio (es. "python\n")
        code_part = rest.split("```", 1)[0]
        code_part = code_part.split("\n", 1)[1] if "\n" in code_part else code_part
        return (thought or None), code_part.strip() or None

    # Caso 2: tag <code>...</code>
    if "<code>" in text:
        before, _, rest = text.partition("<code>")
        thought = before.strip()
        code_part = rest.split("</code>", 1)[0]
        return (thought or None), code_part.strip() or None

    # Nessun blocco di codice individuato: tutto è "thought"
    return text.strip(), None


# --------------------------------------------------------------------------
# Classificazione delle entry del log
# --------------------------------------------------------------------------


def classify_entry(entry):
    """
    Determina il tipo di una entry del log:
    - 'task'       -> entry iniziale con il task da risolvere
    - 'planning'   -> entry di facts-survey / pianificazione (ha 'plan', non ha 'step_number')
    - 'execution'  -> step di esecuzione vero e proprio (ha 'step_number')
    - 'unknown'    -> tutto il resto
    """
    if "task" in entry and "task_images" in entry and "step_number" not in entry:
        return "task"
    if "step_number" in entry:
        return "execution"
    if "plan" in entry:
        return "planning"
    return "unknown"


# --------------------------------------------------------------------------
# Generazione delle sezioni Markdown
# --------------------------------------------------------------------------


def render_task(entry, index):
    lines = ["## 🎯 Task", ""]
    lines.append(entry.get("task", "n/d"))
    lines.append("")
    return "\n".join(lines)


def render_planning(entry, index, counter):
    title = f"## 🧭 Pianificazione #{counter}"
    lines = [title, ""]

    timing = entry.get("timing") or {}
    tokens = entry.get("token_usage") or {}

    lines.append(f"- **Durata:** {fmt_duration(timing.get('duration'))}")
    lines.append(f"- **Token:** {fmt_tokens(tokens)}")
    lines.append("")

    plan_text = entry.get("plan")
    if plan_text:
        lines.append(
            "<details><summary>Facts survey &amp; piano completo (clicca per espandere)</summary>"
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
        status_badge = "✅ Risposta finale"
    elif error:
        status_badge = "❌ Errore"
    elif entry.get("code_action") is None and not entry.get("tool_calls"):
        status_badge = "⚪ Nessuna azione (step vuoto)"
    else:
        status_badge = "▶️ Eseguito"

    lines = [f"## 🔧 Step {step_num} — {status_badge}", ""]

    timing = entry.get("timing") or {}
    tokens = entry.get("token_usage") or {}
    lines.append(f"- **Durata:** {fmt_duration(timing.get('duration'))}")
    lines.append(f"- **Token:** {fmt_tokens(tokens)}")
    lines.append("")

    # Thought (ragionamento) + eventuale codice, estratti dal testo del modello
    model_output = entry.get("model_output")
    thought, inline_code = split_thought_and_code(model_output)

    if thought:
        lines.append("**💭 Thought (ragionamento del modello):**")
        lines.append("")
        lines.append(thought)
        lines.append("")

    # Codice effettivamente eseguito (preferiamo 'code_action', più affidabile
    # dei tool_calls perché già ripulito dal parser dell'agente)
    code_to_show = entry.get("code_action") or inline_code
    if code_to_show:
        lines.append("**🐍 Codice eseguito:**")
        lines.append("")
        lines.append(code_block(code_to_show, "python"))
        lines.append("")

    # Tool calls "grezzi" (nome tool + id), utile se differiscono dal code_action
    tool_calls = entry.get("tool_calls") or []
    if tool_calls:
        names = ", ".join(
            f"`{tc.get('function', {}).get('name', '?')}` (id: {tc.get('id', '?')})"
            for tc in tool_calls
        )
        lines.append(f"**🛠️ Tool invocati:** {names}")
        lines.append("")

    # Osservazioni (output stampato durante l'esecuzione)
    observations = entry.get("observations")
    if observations:
        lines.append("**👁️ Observation:**")
        lines.append("")
        lines.append(code_block(observations))
        lines.append("")

    # Errori
    if error:
        err_type = error.get("type", "Error")
        err_msg = error.get("message", "")
        lines.append(f"**❌ Errore ({err_type}):**")
        lines.append("")
        lines.append(code_block(err_msg))
        lines.append("")

    # Output finale, se presente
    action_output = entry.get("action_output")
    if action_output is not None:
        lines.append("**📤 Output azione:**")
        lines.append("")
        lines.append(code_block(str(action_output)))
        lines.append("")

    lines.append("---")
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Riepilogo finale
# --------------------------------------------------------------------------


def render_summary(entries):
    lines = ["## 📊 Riepilogo generale", ""]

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

    lines.append(f"- **Fasi di pianificazione:** {n_planning}")
    lines.append(
        f"- **Step di esecuzione:** {n_execution} (di cui in errore: {n_errors})"
    )
    lines.append(f"- **Tempo totale:** {fmt_duration(total_time)}")
    lines.append(
        f"- **Token totali:** input {total_in} · output {total_out} · totale {total_tot}"
    )
    if final_answer is not None:
        lines.append(f"- **Risposta finale:** {final_answer}")
    else:
        lines.append("- **Risposta finale:** non ancora raggiunta in questo log")
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def build_report(entries, source_name):
    parts = []
    parts.append("# Report esecuzione agente smolagents")
    parts.append("")
    parts.append(
        f"*Generato il {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} a partire da `{source_name}`*"
    )
    parts.append("")
    parts.append("---")
    parts.append("")

    planning_counter = 0

    # Riepilogo posizionato in cima per una lettura rapida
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
            # Entry non riconosciuta: la segnaliamo senza bloccare il parsing
            parts.append(f"## ⚠️ Entry #{i} non riconosciuta")
            parts.append("")
            parts.append(code_block(json.dumps(entry, indent=2, ensure_ascii=False)))
            parts.append("")

    return "\n".join(parts)


def main(input_path: Path):
    output_path = input_path.with_suffix("").with_name(input_path.stem + "_report.md")

    with open(input_path, "r", encoding="utf-8") as f:
        entries = json.load(f)

    if not isinstance(entries, list):
        raise ValueError("Il file JSON deve contenere una lista di step/entry.")

    report = build_report(entries, input_path.name)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"Report generato: {output_path}")
