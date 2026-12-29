---
title: Template Final Assignment
emoji: 🕵🏻‍♂️
colorFrom: indigo
colorTo: indigo
sdk: gradio
sdk_version: 5.25.2
app_file: app.py
pinned: false
hf_oauth: true
# optional, default duration is 8 hours/480 minutes. Max duration is 30 days/43200 minutes.
hf_oauth_expiration_minutes: 480
---

# Agente per il test GAIA

Progetto finale del [corso sugli agenti di Hugging Face](https://huggingface.co/learn/agents-course): un agente che risponde a 20 domande tratte dal benchmark [GAIA](https://huggingface.co/gaia-benchmark) e invia le risposte al server del corso, che calcola il punteggio.

L'agente è un `CodeAgent` di [smolagents](https://github.com/huggingface/smolagents): risolve ogni domanda a passi, scrivendo codice Python che usa questi strumenti:

- ricerca sul web e lettura di pagine
- ricerca e lettura di Wikipedia, anche nelle versioni passate
- analisi di video (anche YouTube), audio e immagini
- lettura dei file allegati: fogli di calcolo, testo e codice

I modelli possono girare in locale, con [LM Studio](https://lmstudio.ai), oppure in cloud (Hugging Face e Gemini).

> **File allegati:** 5 domande su 20 hanno un file. Se il server del corso non lo fornisce, viene preso dal [dataset GAIA](https://huggingface.co/datasets/gaia-benchmark/GAIA): apri la pagina con il tuo account Hugging Face e accetta le condizioni di accesso. Senza il file, la domanda viene saltata e segnalata come errore.

## Requisiti

- [uv](https://docs.astral.sh/uv/), che installa anche Python 3.14 se manca
- [Node.js](https://nodejs.org) 22 o successivo, per scaricare i video da YouTube
- un account Hugging Face con un [token di accesso](https://huggingface.co/settings/tokens)
- per l'uso in locale, LM Studio con un modello che accetti immagini

## Configurazione

1. Installa le dipendenze:

   ```bash
   uv sync
   ```

2. Crea un file `.env` nella cartella principale. Per usare i modelli in locale:

   ```bash
   HF_TOKEN=...
   SPACE_ID=utente/nome-dello-space

   TAVILY_API_KEY=...  # facoltativa, per la ricerca web

   AGENT_BACKEND=local
   VIDEO_BACKEND=local
   AUDIO_BACKEND=local
   IMAGE_BACKEND=local
   ```

3. Se usi il modello locale, caricalo in LM Studio con almeno 32.768 token di contesto e avvia il server:

   ```bash
   lms load qwen/qwen3.6-27b --context-length 32768
   lms server start
   ```

### Variabili disponibili

| Variabile | Valori | Se non impostata |
|---|---|---|
| `HF_TOKEN` | token di Hugging Face | serve il login con `hf auth login` |
| `SPACE_ID` | `utente/nome-dello-space`, per il link al codice inviato con le risposte | il link non è valido |
| `AGENT_BACKEND` | `local` (LM Studio) o `hf` (Hugging Face) | `local` |
| `VIDEO_BACKEND`, `AUDIO_BACKEND`, `IMAGE_BACKEND` | `local` o `gemini` | `gemini` se c'è `GOOGLE_API_KEY`, altrimenti `local` |
| `GOOGLE_API_KEY` | chiave di Gemini, necessaria con `gemini` | |
| `TAVILY_API_KEY` | chiave di [Tavily](https://www.tavily.com), per la ricerca web | Tavily viene usato senza chiave, con limiti più bassi |
| `LOCAL_MODEL_ID` | `lm_studio/` seguito dall'id del modello | `lm_studio/qwen/qwen3.6-27b` |
| `LOCAL_API_BASE` | indirizzo del server di LM Studio | `http://localhost:1234/v1` |
| `LOCAL_API_KEY` | qualsiasi valore: LM Studio non lo verifica | `lm-studio` |
| `REVIEWER` | `on` o `off`: controllore che esamina la domanda e la risposta, e interviene se l'agente è bloccato | `on` |
| `WHISPER_MODEL` | modello che trascrive l'audio in locale, es. `small` o `medium` | `small` |

Al primo uso, il modello di trascrizione viene scaricato in automatico (circa 0,5 GB per `small`).

## Avvio

Dalla cartella principale del progetto:

```bash
uv run python -m src.app
```

Poi:

1. Apri l'indirizzo mostrato nel terminale, di solito <http://127.0.0.1:7860>.
2. Accedi con il pulsante di login di Hugging Face.
3. Premi **Run Evaluation & Submit All Answers**. Al termine **le risposte vengono inviate automaticamente** al corso e compare il punteggio.


### Riprendere un giro interrotto

Ogni risposta viene salvata in `reasoning_files/answers_cache.json`. Se rilanci, l'agente lavora solo sulle domande fallite o mancanti. Dopo aver modificato l'agente, togli la spunta a **Reuse cached answers**, altrimenti verrebbero inviate le risposte vecchie.

## Struttura

| Percorso | Contenuto |
|---|---|
| `src/app.py` | interfaccia Gradio, recupero delle domande e invio delle risposte |
| `src/basic_agent.py` | configurazione dell'agente e scelta del modello |
| `src/reviewer.py` | controllore dell'agente |
| `src/attachments.py` | recupero dei file allegati alle domande |
| `src/tools/` | strumenti a disposizione dell'agente |
| `src/answer_cache.py` | salvataggio delle risposte |
| `src/parse_log.py` | report leggibili dai log dell'agente |
| `prompts.yaml` | prompt dell'agente |
| `tests/` | test |

---

Le righe iniziali di questo file configurano lo Space: vedi la [documentazione di Hugging Face](https://huggingface.co/docs/hub/spaces-config-reference).
