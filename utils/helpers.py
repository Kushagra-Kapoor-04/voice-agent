"""
utils/helpers.py — Shared utility functions for the Voice Agent.
"""

import os
import re
from datetime import datetime
from pathlib import Path

# ── Directory Setup ────────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "output"

# Ensure output directory always exists
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def get_output_dir() -> Path:
    """Return the absolute path to the output/ directory."""
    return OUTPUT_DIR


def safe_path(filename: str) -> Path:
    """
    Resolve a filename relative to OUTPUT_DIR and verify it stays inside it.
    Raises ValueError on path traversal attempts.
    """
    # Strip any leading path separators / dots
    filename = filename.strip().lstrip("/\\")

    resolved = (OUTPUT_DIR / filename).resolve()

    # Security check: resolved path must be inside OUTPUT_DIR
    try:
        resolved.relative_to(OUTPUT_DIR.resolve())
    except ValueError:
        raise ValueError(
            f"Security violation: '{filename}' escapes the output directory."
        )

    return resolved


# ── Code Extraction ────────────────────────────────────────────────────────────

def extract_code_block(text: str) -> str:
    """
    Strip markdown fenced code blocks from LLM output.
    Returns raw code string, or the original text if no fences found.

    Supports:
      ```python\\n...\\n```
      ```\\n...\\n```
    """
    pattern = r"```(?:\w+)?\n(.*?)```"
    matches = re.findall(pattern, text, re.DOTALL)
    if matches:
        return "\n\n".join(m.strip() for m in matches)
    # Fallback: return as-is
    return text.strip()


# ── Formatting ─────────────────────────────────────────────────────────────────

def format_timestamp() -> str:
    """Return a human-readable timestamp string."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def format_file_size(path: Path) -> str:
    """Return a human-readable file size for a given path."""
    try:
        size = path.stat().st_size
        if size < 1024:
            return f"{size} B"
        elif size < 1024 ** 2:
            return f"{size / 1024:.1f} KB"
        else:
            return f"{size / 1024**2:.1f} MB"
    except Exception:
        return "unknown"


# ── Intent Helpers ─────────────────────────────────────────────────────────────

INTENT_LABELS = {
    "create_file":  ("📄", "Create File"),
    "write_code":   ("💻", "Write Code"),
    "summarize":    ("📝", "Summarize"),
    "general_chat": ("💬", "General Chat"),
    "unknown":      ("❓", "Unknown"),
}


def intent_display(intent: str) -> tuple[str, str]:
    """Return (emoji, label) for a given intent string."""
    return INTENT_LABELS.get(intent, INTENT_LABELS["unknown"])


def build_result(
    status: str,
    action: str,
    message: str,
    data: dict | None = None,
) -> dict:
    """
    Standardised result dict returned by all tools.

    status : "success" | "error" | "cancelled"
    action : short human-readable description of what happened
    message: longer detail string
    data   : optional extra payload (code text, file path, …)
    """
    return {
        "status": status,
        "action": action,
        "message": message,
        "data": data or {},
        "timestamp": format_timestamp(),
    }
