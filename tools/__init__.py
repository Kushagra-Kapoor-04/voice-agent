"""
tools/__init__.py — Tool registry and intent dispatcher.
"""

from .file_ops import create_file, create_folder
from .code_gen import generate_code
from .summarizer import summarize
from utils.helpers import build_result


# ── Dispatcher ─────────────────────────────────────────────────────────────────

def execute_intent(intent_obj: dict, model: str = "llama3.2") -> dict:
    """
    Dispatch a single intent dict to the appropriate tool.

    Parameters
    ----------
    intent_obj : dict with keys "intent" and "parameters"
    model      : Ollama model name to use for LLM-backed tools

    Returns
    -------
    Standardised result dict from utils.helpers.build_result(...)
    """
    intent = intent_obj.get("intent", "unknown")
    params = intent_obj.get("parameters", {})

    try:
        if intent == "create_file":
            filename = params.get("filename", "untitled.txt")
            content = params.get("content", "")
            return create_file(filename, content)

        elif intent == "write_code":
            filename = params.get("filename", "output.py")
            description = params.get("description", "")
            if not description:
                return build_result(
                    "error", "Write Code",
                    "No description provided for code generation.",
                )
            return generate_code(filename, description, model=model)

        elif intent == "summarize":
            text = params.get("text", "")
            save_to = params.get("save_to") or None
            if not text:
                return build_result(
                    "error", "Summarize",
                    "No text provided to summarize.",
                )
            return summarize(text, save_to=save_to, model=model)

        elif intent == "general_chat":
            # general_chat is handled in app.py directly (needs chat_history)
            # Return a marker so app.py knows to call llm.chat()
            return build_result(
                "chat", "General Chat",
                params.get("message", ""),
                data={"message": params.get("message", "")},
            )

        else:
            return build_result(
                "error", "Unknown Intent",
                f"I don't know how to handle the intent '{intent}'. "
                "Try asking me to create a file, write code, or summarize text.",
            )

    except Exception as exc:
        return build_result(
            "error", intent.replace("_", " ").title(),
            f"Tool execution failed: {exc}",
        )
