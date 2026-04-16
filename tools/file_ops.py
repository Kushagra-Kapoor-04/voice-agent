"""
tools/file_ops.py — Safe file and folder creation within output/.

All writes are restricted to the output/ directory.
Path traversal (e.g. "../../../etc/passwd") is blocked.
"""

from pathlib import Path

from utils.helpers import safe_path, build_result, get_output_dir


def create_file(filename: str, content: str = "") -> dict:
    """
    Create a file inside output/.

    Parameters
    ----------
    filename : name of the file (e.g. "notes.txt" or "subdir/notes.txt")
    content  : initial text content (default: empty)

    Returns
    -------
    Standardised result dict.
    """
    try:
        target = safe_path(filename)

        # Create any intermediate subdirectories
        target.parent.mkdir(parents=True, exist_ok=True)

        # Write file (overwrite if exists)
        target.write_text(content, encoding="utf-8")

        rel = target.relative_to(get_output_dir())
        return build_result(
            status="success",
            action="Create File",
            message=f"File created at `output/{rel}`",
            data={"path": str(target), "relative": str(rel), "size": target.stat().st_size},
        )

    except ValueError as exc:
        # Path traversal attempt
        return build_result("error", "Create File", str(exc))
    except Exception as exc:
        return build_result("error", "Create File", f"Failed to create file: {exc}")


def create_folder(foldername: str) -> dict:
    """
    Create a folder inside output/.

    Parameters
    ----------
    foldername : folder path relative to output/

    Returns
    -------
    Standardised result dict.
    """
    try:
        target = safe_path(foldername)
        target.mkdir(parents=True, exist_ok=True)

        rel = target.relative_to(get_output_dir())
        return build_result(
            status="success",
            action="Create Folder",
            message=f"Folder created at `output/{rel}`",
            data={"path": str(target), "relative": str(rel)},
        )

    except ValueError as exc:
        return build_result("error", "Create Folder", str(exc))
    except Exception as exc:
        return build_result("error", "Create Folder", f"Failed to create folder: {exc}")


def list_output_files() -> list[dict]:
    """
    List all files currently in output/.
    Returns a list of dicts with 'name', 'path', 'size', 'modified'.
    """
    output_dir = get_output_dir()
    files = []
    try:
        for f in sorted(output_dir.rglob("*")):
            if f.is_file() and f.name != ".gitkeep":
                stat = f.stat()
                files.append({
                    "name": f.relative_to(output_dir).as_posix(),
                    "path": str(f),
                    "size": stat.st_size,
                    "modified": stat.st_mtime,
                })
    except Exception:
        pass
    return files
