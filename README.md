---
title: GAIA Benchmark Agent
emoji: 🕵🏻‍♂️
colorFrom: indigo
colorTo: indigo
sdk: gradio
sdk_version: 6.32.0
python_version: "3.14"
app_file: app.py
pinned: false
license: mit
hf_oauth: true
# optional, default duration is 8 hours/480 minutes. Max duration is 30 days/43200 minutes.
hf_oauth_expiration_minutes: 480
---

# GAIA Benchmark Agent

Final project for the [Hugging Face Agents Course](https://huggingface.co/learn/agents-course): an agent that answers 20 questions taken from the [GAIA](https://huggingface.co/gaia-benchmark) benchmark and submits the answers to the course server, which calculates the score.

The agent is a [smolagents](https://github.com/huggingface/smolagents) `CodeAgent`: it solves each question step by step, writing Python code that uses these tools:

- web search and web page reading
- Wikipedia search and reading, including past versions of a page
- video (including YouTube), audio and image analysis
- reading of attached files: spreadsheets, text and code

The models can run locally, with [LM Studio](https://lmstudio.ai), or in the cloud (Hugging Face and Gemini).

Built with the help of [Claude Code](https://claude.com/claude-code). I set the goals, chose the architecture trade-offs and evaluated the results.

> **Attached files:** 5 of the 20 questions come with a file. If the course server does not provide it, it is taken from the [GAIA dataset](https://huggingface.co/datasets/gaia-benchmark/GAIA): open that page with your Hugging Face account and accept the access conditions. Without the file, the question is skipped and reported as an error.

## Results

The agent earned the course certificate with every model running locally. These are the figures for the full run of 29 December 2026:

| | |
|---|---|
| **Score** | **19 out of 20 (95%)** |
| Questions answered | 20 out of 20 |
| Total time | about 4 h 20 min |
| Model calls | 187 |
| Tokens | 1.46 million (1.21 million input, 0.25 million output) |
| Web searches | 43 |

**Setup:** Apple M5 Pro with 64 GB of memory, `qwen/qwen3.6-27b` in LM Studio with a 32,768-token context, Whisper `small` for audio, Tavily for web search, reviewer on.

**How to read the score:** it covers only these 20 questions, and some of them were used to improve the agent during development. It is not an estimate of the performance on the full GAIA benchmark. The figures come from a single run: times and answers can change from one run to the next.

## Requirements

- [uv](https://docs.astral.sh/uv/), which also installs Python 3.14 if it is missing
- [Node.js](https://nodejs.org) 22 or later, to download YouTube videos
- a Hugging Face account with an [access token](https://huggingface.co/settings/tokens)
- for local use, LM Studio with a model that accepts images

## Configuration

1. Install the dependencies:

   ```bash
   uv sync
   ```

2. Create a `.env` file in the main folder. To run the models locally:

   ```bash
   HF_TOKEN=...
   SPACE_ID=username/space-name

   TAVILY_API_KEY=...  # optional, for web search

   AGENT_BACKEND=local
   VIDEO_BACKEND=local
   AUDIO_BACKEND=local
   IMAGE_BACKEND=local
   ```

3. If you use the local model, load it in LM Studio with a context of at least 32,768 tokens and start the server:

   ```bash
   lms load qwen/qwen3.6-27b --context-length 32768
   lms server start
   ```

### Available variables

| Variable | Values | If not set |
|---|---|---|
| `HF_TOKEN` | Hugging Face token | you need to log in with `hf auth login` |
| `SPACE_ID` | `username/space-name`, for the link to the code submitted with the answers | the link is not valid |
| `AGENT_BACKEND` | `local` (LM Studio) or `hf` (Hugging Face) | `local` |
| `VIDEO_BACKEND`, `AUDIO_BACKEND`, `IMAGE_BACKEND` | `local` or `gemini` | `gemini` if `GOOGLE_API_KEY` is set, otherwise `local` |
| `GOOGLE_API_KEY` | Gemini key, required with `gemini` | |
| `TAVILY_API_KEY` | [Tavily](https://www.tavily.com) key, for web search | Tavily is used without a key, with lower limits |
| `LOCAL_MODEL_ID` | `lm_studio/` followed by the model id | `lm_studio/qwen/qwen3.6-27b` |
| `LOCAL_API_BASE` | address of the LM Studio server | `http://localhost:1234/v1` |
| `LOCAL_API_KEY` | any value: LM Studio does not check it | `lm-studio` |
| `REVIEWER` | `on` or `off`: a reviewer that examines the question and the answer, and steps in if the agent is stuck | `on` |
| `WHISPER_MODEL` | model that transcribes audio locally, e.g. `small` or `medium` | `small` |

The transcription model is downloaded automatically the first time it is used (about 0.5 GB for `small`).

## Usage

From the main folder of the project:

```bash
uv run python -m src.app
```

Then:

1. Open the address shown in the terminal, usually <http://127.0.0.1:7860>.
2. Sign in with the Hugging Face login button.
3. Press **Run Evaluation & Submit All Answers**. At the end, **the answers are submitted automatically** to the course and the score is shown.

A full local run takes hours. On a Mac, use `caffeinate -i uv run python -m src.app` to keep the computer from going to sleep while idle.

### On a Hugging Face Space

A Space cannot reach LM Studio on your computer: in its settings, set `AGENT_BACKEND=hf` and add `HF_TOKEN` and `GOOGLE_API_KEY` as secrets.

### Resuming an interrupted run

Each answer is saved in `reasoning_files/answers_cache.json`. If you start again, the agent only works on failed or missing questions. After changing the agent, clear **Reuse cached answers**, otherwise the old answers would be submitted.

## Structure

| Path | Contents |
|---|---|
| `app.py` | entry point of the Hugging Face Space |
| `src/app.py` | Gradio interface, question download and answer submission |
| `src/basic_agent.py` | agent configuration and model selection |
| `src/reviewer.py` | reviewer that checks the agent |
| `src/attachments.py` | download of the files attached to the questions |
| `src/tools/` | tools available to the agent |
| `src/answer_cache.py` | answer storage |
| `src/parse_log.py` | readable reports from the agent logs |
| `prompts.yaml` | agent prompts |
| `tests/` | tests |

## License

Released under the [MIT License](LICENSE). `prompts.yaml` comes from [smolagents](https://github.com/huggingface/smolagents), distributed by Hugging Face under the Apache 2.0 license.

---

The first lines of this file configure the Space: see the [Hugging Face documentation](https://huggingface.co/docs/hub/spaces-config-reference).
