"""
app.py — Voice-Controlled Local AI Agent
Streamlit UI with dark theme, pipeline display, and human-in-the-loop confirmation.
"""

import os
import sys
import json
import time

import streamlit as st
from dotenv import load_dotenv

# ── Path setup ─────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
load_dotenv()

# ── Page config (must be first Streamlit call) ─────────────────────────────────
st.set_page_config(
    page_title="VoiceAgent — Local AI Agent",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Imports after path setup ───────────────────────────────────────────────────
import stt
import llm
from tools import execute_intent
from tools.file_ops import list_output_files
from utils.helpers import intent_display, format_timestamp

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* ── Google Font ── */
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
  }

  /* ── Global dark background ── */
  .stApp {
    background: linear-gradient(135deg, #0d0d1a 0%, #0a0f1e 50%, #0d1117 100%);
    min-height: 100vh;
  }

  /* ── Sidebar ── */
  [data-testid="stSidebar"] {
    background: rgba(13, 13, 26, 0.95) !important;
    border-right: 1px solid rgba(139, 92, 246, 0.2);
  }
  [data-testid="stSidebar"] .stMarkdown p { color: #a0aec0; }

  /* ── Hero banner ── */
  .hero-banner {
    background: linear-gradient(135deg, #6d28d9 0%, #3b82f6 50%, #06b6d4 100%);
    padding: 2.5rem 2rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
  }
  .hero-banner::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(circle, rgba(255,255,255,0.05) 0%, transparent 60%);
    animation: shimmer 6s infinite linear;
  }
  @keyframes shimmer {
    0% { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
  }
  .hero-title {
    font-size: 2.2rem;
    font-weight: 700;
    color: white;
    margin: 0;
    text-shadow: 0 2px 20px rgba(0,0,0,0.3);
  }
  .hero-subtitle {
    font-size: 1rem;
    color: rgba(255,255,255,0.8);
    margin-top: 0.4rem;
  }

  /* ── Pipeline cards ── */
  .pipeline-card {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 0.8rem;
    transition: all 0.3s ease;
  }
  .pipeline-card.active {
    border-color: rgba(139, 92, 246, 0.6);
    background: rgba(139, 92, 246, 0.08);
    box-shadow: 0 0 20px rgba(139, 92, 246, 0.15);
  }
  .pipeline-card.success {
    border-color: rgba(16, 185, 129, 0.5);
    background: rgba(16, 185, 129, 0.06);
  }
  .pipeline-card.error {
    border-color: rgba(239, 68, 68, 0.5);
    background: rgba(239, 68, 68, 0.06);
  }
  .pipeline-step-title {
    font-size: 0.8rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #8b5cf6;
    margin-bottom: 0.5rem;
  }
  .pipeline-step-title.success { color: #10b981; }
  .pipeline-step-title.error   { color: #ef4444; }

  /* ── Pulse animation for active step ── */
  @keyframes pulse-border {
    0%, 100% { box-shadow: 0 0 15px rgba(139, 92, 246, 0.2); }
    50%       { box-shadow: 0 0 30px rgba(139, 92, 246, 0.5); }
  }
  .pipeline-card.active { animation: pulse-border 2s infinite; }

  /* ── Result text ── */
  .result-text {
    color: #e2e8f0;
    font-size: 0.95rem;
    line-height: 1.6;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .transcript-text {
    color: #c4b5fd;
    font-size: 1.05rem;
    font-style: italic;
    line-height: 1.6;
  }

  /* ── Intent badge ── */
  .intent-badge {
    display: inline-block;
    background: linear-gradient(135deg, #7c3aed, #3b82f6);
    color: white;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 0.25rem 0.75rem;
    border-radius: 999px;
    margin-right: 0.4rem;
    margin-bottom: 0.4rem;
  }

  /* ── Code block ── */
  .code-output {
    background: #0d1117;
    border: 1px solid rgba(139, 92, 246, 0.3);
    border-radius: 8px;
    padding: 1rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.85rem;
    color: #c9d1d9;
    overflow-x: auto;
    white-space: pre;
    max-height: 400px;
    overflow-y: auto;
  }

  /* ── History entry ── */
  .history-entry {
    background: rgba(255,255,255,0.03);
    border-left: 3px solid #6d28d9;
    border-radius: 0 8px 8px 0;
    padding: 0.6rem 0.9rem;
    margin-bottom: 0.5rem;
    font-size: 0.82rem;
    color: #94a3b8;
  }

  /* ── Status indicator dots ── */
  .dot-success { color: #10b981; }
  .dot-error   { color: #ef4444; }
  .dot-pending { color: #f59e0b; }
  .dot-chat    { color: #3b82f6; }

  /* ── Dividers ── */
  hr { border-color: rgba(255,255,255,0.06) !important; }

  /* ── Override Streamlit button ── */
  .stButton > button {
    background: linear-gradient(135deg, #7c3aed, #3b82f6);
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    transition: all 0.2s ease;
  }
  .stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 20px rgba(124, 58, 237, 0.4);
  }

  /* ── Confirmation box ── */
  .confirm-box {
    background: rgba(245, 158, 11, 0.1);
    border: 1px solid rgba(245, 158, 11, 0.4);
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin-bottom: 1rem;
  }

  /* ── Tab styling ── */
  .stTabs [data-baseweb="tab"] {
    color: #94a3b8;
    font-weight: 500;
  }
  .stTabs [aria-selected="true"] {
    color: #a78bfa !important;
  }

  /* ── File list ── */
  .file-item {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.4rem 0.6rem;
    border-radius: 6px;
    font-size: 0.82rem;
    color: #94a3b8;
    border: 1px solid rgba(255,255,255,0.05);
    margin-bottom: 0.3rem;
  }
</style>
""", unsafe_allow_html=True)


# ── Session State Init ─────────────────────────────────────────────────────────
def init_state():
    defaults = {
        "chat_history": [],        # [{role, content}]
        "action_log": [],          # list of result dicts
        "pending_intents": [],     # intents awaiting confirmation
        "transcript": "",
        "ollama_model": "llama3.2",
        "pipeline": {              # pipeline step states
            "stt": None,           # None | "active" | "success" | "error"
            "intent": None,
            "action": None,
            "result": None,
        },
        "pipeline_data": {},       # stores step outputs
        "awaiting_confirm": False,
        "ollama_online": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.divider()

    # Local STT Info
    st.markdown("**🎤 Local STT** *(Speech-to-Text)*")
    st.info("Using **Faster-Whisper** (Local CPU). No API key required.")
    st.divider()

    # Ollama model selection
    st.markdown("**🦙 Ollama Model** *(for LLM)*")

    ollama_ok, ollama_err = llm.check_connection()
    st.session_state.ollama_online = ollama_ok

    if ollama_ok:
        available_models = llm.list_models()
        if available_models:
            chosen = st.selectbox(
                "Model",
                options=available_models,
                index=0 if st.session_state.ollama_model not in available_models
                      else available_models.index(st.session_state.ollama_model),
                label_visibility="collapsed",
            )
            st.session_state.ollama_model = chosen
            st.success(f"✅ Ollama connected — {len(available_models)} model(s)")
        else:
            st.warning("⚠️ Ollama running but no models found.\nRun: `ollama pull llama3.2`")
            st.session_state.ollama_model = st.text_input(
                "Model name", value=st.session_state.ollama_model, label_visibility="collapsed"
            )
    else:
        st.error("❌ Ollama offline")
        st.caption("Install Ollama and run: `ollama pull llama3.2`")
        st.session_state.ollama_model = st.text_input(
            "Model name (when online)",
            value=st.session_state.ollama_model,
            label_visibility="collapsed",
        )

    st.divider()

    # Output files
    st.markdown("**📁 Output Files**")
    output_files = list_output_files()
    if output_files:
        for f in output_files[-10:]:
            size = f["size"]
            size_str = f"{size} B" if size < 1024 else f"{size//1024} KB"
            st.markdown(
                f'<div class="file-item">📄 {f["name"]} <span style="margin-left:auto;opacity:0.5">{size_str}</span></div>',
                unsafe_allow_html=True,
            )
    else:
        st.caption("*No output files yet.*")

    st.divider()

    # Session history summary
    st.markdown("**🕒 Session History**")
    if st.session_state.action_log:
        for entry in reversed(st.session_state.action_log[-5:]):
            icon = "✅" if entry["status"] == "success" else ("💬" if entry["status"] == "chat" else "❌")
            st.markdown(
                f'<div class="history-entry">{icon} <b>{entry["action"]}</b><br>'
                f'<span style="color:#64748b">{entry["timestamp"]}</span></div>',
                unsafe_allow_html=True,
            )
    else:
        st.caption("*No actions yet.*")

    if st.button("🗑️ Clear Session", use_container_width=True):
        for key in ["chat_history", "action_log", "pending_intents",
                    "transcript", "pipeline_data", "awaiting_confirm"]:
            st.session_state[key] = [] if isinstance(st.session_state[key], list) else (
                {} if isinstance(st.session_state[key], dict) else (
                    False if isinstance(st.session_state[key], bool) else ""
                )
            )
        st.session_state.pipeline = {k: None for k in st.session_state.pipeline}
        st.rerun()


# ── Hero Banner ────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
  <div class="hero-title">🎙️ VoiceAgent</div>
  <div class="hero-subtitle">
    Speak a command → transcribe → classify intent → execute locally
  </div>
</div>
""", unsafe_allow_html=True)


# ── Audio Input ────────────────────────────────────────────────────────────────
st.markdown("### 🎤 Audio Input")
tab_record, tab_upload, tab_text = st.tabs(["🎙️ Record", "📁 Upload File", "⌨️ Type Text"])

audio_bytes: bytes | None = None
audio_filename: str = "audio.wav"

with tab_record:
    st.caption("Click the microphone button below to record. Click again to stop.")
    recorded = st.audio_input("Record your command", key="audio_recorder")
    if recorded:
        audio_bytes = recorded.getvalue()
        audio_filename = "recorded.wav"
        st.audio(recorded)

with tab_upload:
    st.caption("Upload a `.wav` or `.mp3` audio file.")
    uploaded = st.file_uploader(
        "Upload audio file",
        type=["wav", "mp3", "m4a", "ogg", "flac"],
        label_visibility="collapsed",
    )
    if uploaded:
        audio_bytes = uploaded.getvalue()
        audio_filename = uploaded.name
        st.audio(uploaded)

with tab_text:
    st.caption("Skip STT — type your command directly for testing.")
    text_input = st.text_area(
        "Type your command",
        placeholder="e.g. Create a Python file with a retry function and save it as retry.py",
        height=100,
        label_visibility="collapsed",
    )
    if st.button("▶️ Run Command", key="run_text", use_container_width=False):
        st.session_state.transcript = text_input.strip()
        st.session_state.pipeline = {"stt": "success", "intent": "active", "action": None, "result": None}
        st.session_state.pipeline_data = {"transcript": text_input.strip()}
        st.session_state.awaiting_confirm = False
        st.session_state.pending_intents = []


# ── Process audio if present ───────────────────────────────────────────────────
col_run, col_reset = st.columns([2, 1])

with col_run:
    run_clicked = st.button(
        "🚀 Process Audio",
        use_container_width=True,
        disabled=audio_bytes is None,
    )
with col_reset:
    if st.button("↺ Reset Pipeline", use_container_width=True):
        st.session_state.pipeline = {k: None for k in st.session_state.pipeline}
        st.session_state.pipeline_data = {}
        st.session_state.pending_intents = []
        st.session_state.awaiting_confirm = False
        st.rerun()


if run_clicked and audio_bytes:

    st.session_state.pipeline = {"stt": "active", "intent": None, "action": None, "result": None}
    st.session_state.pipeline_data = {}
    st.session_state.pending_intents = []
    st.session_state.awaiting_confirm = False

    # ── Step 1: STT ────────────────────────────────────────────────────────────
    with st.spinner("🎤 Transcribing audio…"):
        try:
            transcript = stt.transcribe(
                audio_bytes,
                filename=audio_filename,
            )
            st.session_state.transcript = transcript
            st.session_state.pipeline["stt"] = "success"
            st.session_state.pipeline_data["transcript"] = transcript
            st.session_state.chat_history.append({"role": "user", "content": transcript})
        except Exception as exc:
            st.session_state.pipeline["stt"] = "error"
            st.session_state.pipeline_data["stt_error"] = str(exc)
            st.rerun()


# ── Step 2: Intent Classification ──────────────────────────────────────────────
if (
    st.session_state.pipeline.get("stt") == "success"
    and st.session_state.pipeline.get("intent") is None
    and not st.session_state.awaiting_confirm
):
    if not st.session_state.ollama_online:
        st.session_state.pipeline["intent"] = "error"
        st.session_state.pipeline_data["intent_error"] = (
            "Ollama is offline. Please start Ollama and pull a model."
        )
    else:
        with st.spinner("🧠 Classifying intent…"):
            try:
                transcript = st.session_state.pipeline_data.get("transcript", "")
                result = llm.classify_intent(
                    transcript,
                    chat_history=st.session_state.chat_history,
                    model=st.session_state.ollama_model,
                )
                st.session_state.pipeline["intent"] = "success"
                st.session_state.pipeline_data["intents"] = result["intents"]
                st.session_state.pending_intents = result["intents"].copy()
                st.session_state.awaiting_confirm = True
            except Exception as exc:
                st.session_state.pipeline["intent"] = "error"
                st.session_state.pipeline_data["intent_error"] = str(exc)


# ── Pipeline Display ───────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### ⚡ Pipeline")

pipeline = st.session_state.pipeline
data = st.session_state.pipeline_data

def step_card(icon, step_key, label, content_html, state=None):
    """Render a pipeline step card."""
    effective_state = state or pipeline.get(step_key)
    cls = f"pipeline-card {effective_state or ''}"
    title_cls = f"pipeline-step-title {effective_state or ''}"
    status_icon = {"success": "✅", "error": "❌", "active": "⏳"}.get(effective_state, "○")
    st.markdown(
        f'<div class="{cls}">'
        f'  <div class="{title_cls}">{status_icon} {icon} {label}</div>'
        f'  {content_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


# Step 1 — Transcription
stt_content = ""
if data.get("transcript"):
    stt_content = f'<div class="transcript-text">"{data["transcript"]}"</div>'
elif data.get("stt_error"):
    stt_content = f'<div class="result-text" style="color:#ef4444">{data["stt_error"]}</div>'
else:
    stt_content = '<div class="result-text" style="color:#475569">Waiting for audio input…</div>'

step_card("🎤", "stt", "Step 1 — Transcription", stt_content)

# Step 2 — Intent Detection
intent_content = ""
if data.get("intents"):
    badges = "".join(
        f'<span class="intent-badge">{intent_display(i["intent"])[0]} {intent_display(i["intent"])[1]}</span>'
        for i in data["intents"]
    )
    params_list = "".join(
        f'<div style="font-size:0.82rem;color:#64748b;margin-top:0.3rem">'
        f'↳ {i["intent"]}: {json.dumps(i.get("parameters", {}), ensure_ascii=False)}</div>'
        for i in data["intents"]
    )
    intent_content = badges + params_list
elif data.get("intent_error"):
    intent_content = f'<div class="result-text" style="color:#ef4444">{data["intent_error"]}</div>'
else:
    intent_content = '<div class="result-text" style="color:#475569">Waiting for transcription…</div>'

step_card("🧠", "intent", "Step 2 — Intent Detection", intent_content)

# Step 3 — Action (confirmation)
action_content = '<div class="result-text" style="color:#475569">Waiting for intent…</div>'
if data.get("intents") and st.session_state.awaiting_confirm:
    file_intents = [i for i in st.session_state.pending_intents
                    if i["intent"] in ("write_code", "create_file")]
    has_file_ops = bool(file_intents)
    action_summary = ", ".join(
        f'{intent_display(i["intent"])[0]} {i["intent"]}'
        for i in st.session_state.pending_intents
    )
    action_content = f'<div class="result-text">Ready to execute: <b>{action_summary}</b></div>'
    if has_file_ops:
        action_content += '<div style="color:#f59e0b;font-size:0.85rem;margin-top:0.4rem">⚠️ This will write files to <code>output/</code></div>'
    pipeline["action"] = "active"

step_card("⚡", "action", "Step 3 — Action", action_content)

# Step 4 — Result
result_content = '<div class="result-text" style="color:#475569">Waiting for action…</div>'
if data.get("results"):
    parts = []
    for r in data["results"]:
        if r["status"] == "success":
            parts.append(f'<div style="color:#10b981;font-weight:600">✅ {r["action"]}: {r["message"]}</div>')
            # Show generated code if present
            if r.get("data", {}).get("code"):
                parts.append(f'<div class="code-output">{r["data"]["code"]}</div>')
            elif r.get("data", {}).get("summary"):
                parts.append(f'<div class="result-text" style="margin-top:0.5rem">{r["data"]["summary"]}</div>')
            elif r.get("status") == "chat":
                parts.append(f'<div class="result-text" style="margin-top:0.5rem">{r.get("data", {}).get("response", "")}</div>')
        elif r["status"] == "chat":
            parts.append(f'<div class="result-text">{r["data"].get("response", r["message"])}</div>')
        else:
            parts.append(f'<div style="color:#ef4444">❌ {r["action"]}: {r["message"]}</div>')
    result_content = "".join(parts)
    pipeline["result"] = "success" if all(r["status"] in ("success", "chat") for r in data["results"]) else "error"

step_card("📋", "result", "Step 4 — Result", result_content)


# ── Human-in-the-Loop Confirmation ────────────────────────────────────────────
if st.session_state.awaiting_confirm and st.session_state.pending_intents:
    st.markdown("---")
    st.markdown(
        '<div class="confirm-box">'
        '<b>🤔 Confirm Action</b><br>'
        'Review the detected intents below and confirm or cancel execution.'
        '</div>',
        unsafe_allow_html=True,
    )
    with st.expander("📋 Detected Intents (click to expand)", expanded=True):
        st.json(st.session_state.pending_intents)

    col_yes, col_no = st.columns(2)
    with col_yes:
        if st.button("✅ Confirm & Execute", use_container_width=True, key="confirm_btn"):
            st.session_state.awaiting_confirm = False
            results = []
            model = st.session_state.ollama_model

            for intent_obj in st.session_state.pending_intents:
                with st.spinner(f"Executing: {intent_obj['intent']}…"):
                    result = execute_intent(intent_obj, model=model)

                    # Handle general_chat specially — call LLM for response
                    if result["status"] == "chat":
                        msg = result["data"].get("message", "")
                        try:
                            response = llm.chat(
                                msg,
                                chat_history=st.session_state.chat_history,
                                model=model,
                            )
                            result["data"]["response"] = response
                            result["message"] = response
                            st.session_state.chat_history.append(
                                {"role": "assistant", "content": response}
                            )
                        except Exception as exc:
                            result["status"] = "error"
                            result["message"] = str(exc)

                    results.append(result)
                    st.session_state.action_log.append(result)

            st.session_state.pipeline_data["results"] = results
            st.session_state.pending_intents = []
            st.session_state.pipeline["result"] = "success"
            st.rerun()

    with col_no:
        if st.button("❌ Cancel", use_container_width=True, key="cancel_btn"):
            cancelled = {
                "status": "cancelled",
                "action": "User Cancelled",
                "message": "Action cancelled by user.",
                "data": {},
                "timestamp": format_timestamp(),
            }
            st.session_state.pipeline_data["results"] = [cancelled]
            st.session_state.pending_intents = []
            st.session_state.awaiting_confirm = False
            st.session_state.action_log.append(cancelled)
            st.rerun()


# ── Chat History Display ───────────────────────────────────────────────────────
if st.session_state.chat_history:
    st.markdown("---")
    st.markdown("### 💬 Conversation Context")
    with st.expander(f"Session memory ({len(st.session_state.chat_history)} messages)", expanded=False):
        for msg in st.session_state.chat_history:
            role_icon = "🧑" if msg["role"] == "user" else "🤖"
            role_label = "You" if msg["role"] == "user" else "Agent"
            st.markdown(
                f'<div class="history-entry"><b>{role_icon} {role_label}:</b> {msg["content"]}</div>',
                unsafe_allow_html=True,
            )


# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    '<div style="text-align:center;color:#334155;font-size:0.8rem">'
    'VoiceAgent · STT: Faster-Whisper (Local) · LLM: Ollama · Files restricted to <code>output/</code>'
    '</div>',
    unsafe_allow_html=True,
)
