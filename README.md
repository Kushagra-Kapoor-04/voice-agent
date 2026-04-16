# 🎙️ VoiceAgent — Voice-Controlled Local AI Agent

A voice-powered AI agent that transcribes audio input, classifies intent using a local LLM, and executes local tools — all displayed in a polished Streamlit UI.

---

## ✨ Features

| Feature | Detail |
|---------|--------|
| 🎤 Audio Input | Microphone recording **or** file upload (wav, mp3, m4a, ogg, flac) |
| 📝 Speech-to-Text | **Local Faster-Whisper** (CPU optimized, no API key) |
| 🧠 Intent Detection | Ollama local LLM (compound command support) |
| 📄 Create File | Create files in `output/` |
| 💻 Write Code | Generate & save code via LLM |
| 📋 Summarize | Summarize inline text, optionally save |
| 💬 General Chat | Conversational response with session memory |
| 🤔 Confirmation | Human-in-the-loop approval before file writes |
| ⌨️ Text Mode | Type commands directly (useful for testing) |

---

## 🏗️ Architecture

```
Audio Input (mic/file)
       │
       ▼
  stt.py (Local Faster-Whisper)
       │ transcript (CPU inference)
       ▼
  llm.py (Ollama) ─── classify_intent() ──▶ [{intent, params}, ...]
       │
       ▼
  tools/ dispatcher
  ├── file_ops.py   → create_file / create_folder
  ├── code_gen.py   → generate_code (LLM) → save to output/
  └── summarizer.py → summarize (LLM) → optional save
       │
       ▼
  app.py (Streamlit UI) — pipeline display + confirmation
```

---

## 📂 Project Structure

```
voice-agent/
├── app.py              # Streamlit UI (main entry point)
├── stt.py              # Speech-to-text via Groq Whisper
├── llm.py              # Intent classification & LLM via Ollama
├── tools/
│   ├── __init__.py     # Tool registry & dispatcher
│   ├── file_ops.py     # File/folder creation (restricted to output/)
│   ├── code_gen.py     # Code generation via LLM
│   └── summarizer.py   # Text summarization via LLM
├── utils/
│   └── helpers.py      # Shared utilities (safe paths, formatting)
├── output/             # ⚠️ All agent-created files go here
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🚀 Quick Start

### 1. Prerequisites

- **Python 3.10+**
- **Ollama** — [Download here](https://ollama.com)
- **FFmpeg** — Required by Faster-Whisper for audio processing.

### 2. Install Ollama & pull a model

```bash
# After installing Ollama from https://ollama.com
ollama pull llama3.2
```

### 3. Clone & install dependencies

```bash
cd voice-agent
python -m pip install -r requirements.txt
```

### 4. Run the app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 🎮 Usage

### Example commands (speak or type):

| What you say | Intent | What happens |
|---|---|---|
| *"Create a file called notes.txt"* | `create_file` | `output/notes.txt` created |
| *"Write a Python retry function and save it as retry.py"* | `write_code` | Code generated → `output/retry.py` |
| *"Summarize this: Machine learning is..."* | `summarize` | Summary displayed |
| *"Summarize this and save it to summary.txt"* | `summarize` (compound) | Summary saved → `output/summary.txt` |
| *"What is recursion?"* | `general_chat` | Conversational answer |

### Pipeline Flow

1. **🎤 Transcription** — Audio → text via Groq Whisper
2. **🧠 Intent Detection** — Text → structured intent JSON via Ollama
3. **⚡ Action** — Confirmation prompt (for file writes), then tool execution
4. **📋 Result** — Output displayed with code highlighting or file path

---

## 🔒 Safety

- **All file writes are restricted to `output/`** — path traversal attacks (`../`) are blocked
- Human-in-the-loop confirmation before executing any file operation
- Graceful error handling throughout the pipeline

---

## 🤖 Model Choices & Justification

### Speech-to-Text: Faster-Whisper (Local)

**Why local Faster-Whisper?**

To fulfill the objective of a **Local AI Agent**, we use Faster-Whisper — a reimplementation of OpenAI's Whisper model that runs significantly faster on CPUs than the original. 

- **Privacy**: No audio data leaves your machine.
- **Independence**: No dependence on cloud APIs or rate limits.
- **Hardware Optimization**: Uses `int8` quantization to remain responsive even on machines without a dedicated GPU.

**Note**: The first time you use the voice feature, the app will automatically download the `base` model (~150MB).

### LLM: Ollama (local)

All text understanding — intent classification, code generation, and summarization — runs locally via Ollama. This keeps user data private and avoids per-token API costs for LLM calls.

**Recommended models by machine capability:**

| Machine | Model | RAM |
|---------|-------|-----|
| CPU only | `llama3.2` (3B) | ~4 GB |
| 8+ GB GPU | `llama3.2` (3B) | ~3 GB VRAM |
| 16+ GB GPU | `llama3.1` (8B) | ~6 GB VRAM |

---

## 🎁 Bonus Features Implemented

| Bonus | Status | Details |
|-------|--------|---------|
| Compound Commands | ✅ | Single utterance → multiple intents executed sequentially |
| Human-in-the-Loop | ✅ | Confirmation dialog before any file write |
| Graceful Degradation | ✅ | Friendly errors for bad audio, offline Ollama, API failures, empty transcription |
| Session Memory | ✅ | Chat history maintained in `st.session_state`, sent to LLM for context |

---

## 🛠️ Troubleshooting

| Problem | Solution |
|---------|----------|
| `Ollama offline` error | Run `ollama serve` or restart Ollama |
| `No models found` | Run `ollama pull llama3.2` |
| `Groq API key missing` | Enter key in sidebar or add to `.env` |
| `Empty transcription` | Check audio is not silent; try uploading a file |
| `JSON parse error` | Try a larger model (`llama3.1:8b`) for better JSON compliance |
