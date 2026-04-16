"""
llm.py — Intent classification & LLM completions via Ollama (local).

All LLM inference runs locally through Ollama.
The `ollama` Python SDK communicates with the Ollama REST server
running on localhost:11434.
"""

import json
import re
from typing import Any

import ollama as _ollama

# ── Defaults ───────────────────────────────────────────────────────────────────

DEFAULT_MODEL = "llama3.2"

# ── System prompts ─────────────────────────────────────────────────────────────

_INTENT_SYSTEM_PROMPT = """\
You are an intent-classification engine for a voice-controlled AI agent.

Given a user utterance, output ONLY a valid JSON object with this structure:
{
  "intents": [
    {
      "intent": "<intent_type>",
      "parameters": { ... }
    }
  ]
}

Allowed intent_types and their required parameters:

1. create_file
   Parameters: {"filename": "<name with extension>"}
   Example utterance: "Create a file called notes.txt"

2. write_code
   Parameters: {"filename": "<name.ext>", "description": "<what to code>"}
   Example utterance: "Write a Python script that sorts a list and save it to sort.py"

3. summarize
   Parameters: {"text": "<text to summarize>", "save_to": "<filename or null>"}
   Example utterance: "Summarize the following: Machine learning is..."
   Note: if the user provides text inline, extract it into "text".
         if they say "save it to X.txt", set save_to accordingly.

4. general_chat
   Parameters: {"message": "<the user's message>"}
   Example utterance: "What is recursion?" or "Hello"

Rules:
- You MUST output ONLY the JSON. No markdown, no explanation, no code fences.
- A single utterance CAN map to multiple intents (compound commands).
  Example: "Summarize this and save it to out.txt" → [summarize with save_to set]
- If unsure, use general_chat.
- Never include any text outside the JSON object.
"""

_CODE_SYSTEM_PROMPT = """\
You are an expert software engineer. Write clean, well-commented, production-quality code.
Output ONLY the code inside a single markdown fenced code block.
No explanations before or after the block.
"""

_SUMMARY_SYSTEM_PROMPT = """\
You are a concise summarizer. Summarize the given text clearly and accurately.
- Keep it under 150 words unless the source is very long.
- Use plain prose, no bullet points.
- Do not add commentary or preamble — start directly with the summary.
"""

_CHAT_SYSTEM_PROMPT = """\
You are a helpful, friendly AI assistant with access to local tools.
Answer clearly and concisely. If the user seems to want to run a tool,
tell them to speak/type a command.
"""


# ── Connection helpers ─────────────────────────────────────────────────────────

def check_connection() -> tuple[bool, str]:
    """
    Verify Ollama is running locally.
    Returns (True, "") on success, or (False, error_message) on failure.
    """
    try:
        _ollama.list()
        return True, ""
    except Exception as exc:
        return False, (
            f"Cannot reach Ollama: {exc}\n\n"
            "Make sure Ollama is installed and running:\n"
            "  1. Download from https://ollama.com\n"
            "  2. Run `ollama serve` (or it starts automatically)\n"
            "  3. Pull a model: `ollama pull llama3.2`"
        )


def list_models() -> list[str]:
    """
    Return a list of locally available Ollama model names.
    Returns an empty list if Ollama is unreachable.
    """
    try:
        result = _ollama.list()
        # result.models is a list of Model objects with a .model attribute
        return [m.model for m in result.models] if result.models else []
    except Exception:
        return []


# ── Core LLM helpers ───────────────────────────────────────────────────────────

def _ollama_chat(
    messages: list[dict],
    model: str = DEFAULT_MODEL,
    temperature: float = 0.2,
) -> str:
    """Low-level wrapper around ollama.chat(). Returns assistant content string."""
    try:
        response = _ollama.chat(
            model=model,
            messages=messages,
            options={"temperature": temperature},
        )
        return response.message.content.strip()
    except _ollama.ResponseError as exc:
        raise RuntimeError(
            f"Ollama error (model='{model}'): {exc.error}\n"
            f"Is the model pulled? Run: ollama pull {model}"
        ) from exc
    except Exception as exc:
        raise RuntimeError(f"Ollama request failed: {exc}") from exc


# ── Public API ─────────────────────────────────────────────────────────────────

def classify_intent(
    text: str,
    chat_history: list[dict] | None = None,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """
    Classify the user's utterance into one or more intents.

    Returns a dict like:
      {"intents": [{"intent": "write_code", "parameters": {...}}, ...]}

    On JSON parse failure, falls back to a general_chat intent.
    """
    if not text or not text.strip():
        raise ValueError("Cannot classify empty text.")

    messages: list[dict] = [{"role": "system", "content": _INTENT_SYSTEM_PROMPT}]

    # Include recent chat history for context (last 6 turns)
    if chat_history:
        for entry in chat_history[-6:]:
            messages.append({"role": entry["role"], "content": entry["content"]})

    messages.append({"role": "user", "content": text.strip()})

    raw = _ollama_chat(messages, model=model, temperature=0.1)

    # ── Parse JSON ────────────────────────────────────────────────────────────
    # Strip accidental markdown fences if the model wraps in ```json ... ```
    clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.DOTALL).strip()

    try:
        parsed = json.loads(clean)
        if "intents" not in parsed or not isinstance(parsed["intents"], list):
            raise ValueError("Missing 'intents' array")
        return parsed
    except Exception:
        # Graceful degradation: treat as general chat
        return {
            "intents": [
                {
                    "intent": "general_chat",
                    "parameters": {"message": text.strip()},
                    "_parse_warning": f"Could not parse LLM response as JSON. Raw: {raw[:200]}",
                }
            ]
        }


def chat(
    prompt: str,
    system_prompt: str = _CHAT_SYSTEM_PROMPT,
    chat_history: list[dict] | None = None,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.7,
) -> str:
    """
    Generic LLM completion via Ollama.
    Used by tools (code_gen, summarizer) and general chat.
    """
    messages: list[dict] = [{"role": "system", "content": system_prompt}]

    if chat_history:
        for entry in chat_history[-6:]:
            messages.append({"role": entry["role"], "content": entry["content"]})

    messages.append({"role": "user", "content": prompt})
    return _ollama_chat(messages, model=model, temperature=temperature)


def generate_code_prompt(description: str, filename: str) -> str:
    """Build the user prompt for code generation."""
    ext = filename.rsplit(".", 1)[-1] if "." in filename else "txt"
    lang_map = {
        "py": "Python", "js": "JavaScript", "ts": "TypeScript",
        "java": "Java", "cpp": "C++", "c": "C", "go": "Go",
        "rs": "Rust", "sh": "Bash", "html": "HTML", "css": "CSS",
        "sql": "SQL", "rb": "Ruby", "php": "PHP",
        "md": "Markdown", "txt": "plain text",
    }
    lang = lang_map.get(ext, ext.upper())
    return f"Write {lang} code for the following:\n\n{description}\n\nFilename: {filename}"


CODE_SYSTEM_PROMPT = _CODE_SYSTEM_PROMPT
SUMMARY_SYSTEM_PROMPT = _SUMMARY_SYSTEM_PROMPT
