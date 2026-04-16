"""
tools/code_gen.py — Generate code via Ollama and save to output/.
"""

from utils.helpers import build_result, extract_code_block
from tools.file_ops import create_file
import llm as _llm


def generate_code(filename: str, description: str, model: str = _llm.DEFAULT_MODEL) -> dict:
    """
    Generate code for a given description and save it to output/<filename>.

    Parameters
    ----------
    filename    : target filename (e.g. "retry.py")
    description : natural language description of what to code
    model       : Ollama model to use

    Returns
    -------
    Standardised result dict with generated code in data["code"].
    """
    if not filename or not filename.strip():
        return build_result("error", "Write Code", "Filename cannot be empty.")
    if not description or not description.strip():
        return build_result("error", "Write Code", "Code description cannot be empty.")

    filename = filename.strip()
    description = description.strip()

    try:
        # Build the prompt and call the LLM
        prompt = _llm.generate_code_prompt(description, filename)
        raw_response = _llm.chat(
            prompt=prompt,
            system_prompt=_llm.CODE_SYSTEM_PROMPT,
            temperature=0.3,
            model=model,
        )

        # Strip markdown fences to get clean code
        code = extract_code_block(raw_response)

        if not code.strip():
            return build_result(
                "error", "Write Code",
                "LLM returned empty code. Try rephrasing your request."
            )

        # Save to output/
        file_result = create_file(filename, code)

        if file_result["status"] != "success":
            return file_result  # Propagate file creation error

        return build_result(
            status="success",
            action="Write Code",
            message=f"Code generated and saved to `output/{filename}`",
            data={
                "code": code,
                "filename": filename,
                "path": file_result["data"]["path"],
                "relative": file_result["data"]["relative"],
                "lines": len(code.splitlines()),
            },
        )

    except RuntimeError as exc:
        return build_result("error", "Write Code", str(exc))
    except Exception as exc:
        return build_result("error", "Write Code", f"Unexpected error: {exc}")
