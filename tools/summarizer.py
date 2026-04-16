"""
tools/summarizer.py — Summarize text via Ollama, optionally saving to output/.
"""

import llm as _llm
from utils.helpers import build_result
from tools.file_ops import create_file


def summarize(
    text: str,
    save_to: str | None = None,
    model: str = _llm.DEFAULT_MODEL,
) -> dict:
    """
    Summarize the provided text using Ollama.

    Parameters
    ----------
    text    : the text to summarize
    save_to : optional filename to save the summary inside output/
    model   : Ollama model to use

    Returns
    -------
    Standardised result dict with summary in data["summary"].
    """
    if not text or not text.strip():
        return build_result("error", "Summarize", "No text provided to summarize.")

    text = text.strip()

    try:
        summary = _llm.chat(
            prompt=f"Please summarize the following text:\n\n{text}",
            system_prompt=_llm.SUMMARY_SYSTEM_PROMPT,
            temperature=0.4,
            model=model,
        )

        if not summary.strip():
            return build_result(
                "error", "Summarize",
                "LLM returned an empty summary. Please try again."
            )

        result_data: dict = {"summary": summary}

        # Optionally save to file
        saved_path = None
        if save_to and save_to.strip():
            file_result = create_file(save_to.strip(), summary)
            if file_result["status"] == "success":
                saved_path = file_result["data"]["relative"]
                result_data["saved_to"] = saved_path
                result_data["path"] = file_result["data"]["path"]
            else:
                # Return success for summary but note the save failure
                result_data["save_error"] = file_result["message"]

        message = f"Text summarized successfully."
        if saved_path:
            message += f" Summary saved to `output/{saved_path}`."

        return build_result(
            status="success",
            action="Summarize",
            message=message,
            data=result_data,
        )

    except RuntimeError as exc:
        return build_result("error", "Summarize", str(exc))
    except Exception as exc:
        return build_result("error", "Summarize", f"Unexpected error: {exc}")
