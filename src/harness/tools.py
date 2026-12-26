from pathlib import Path

from langchain.tools import tool


@tool
def read_file(path: str) -> str:
    """Open a file and return its contents."""
    return Path(path).read_text()


@tool
def write_file(path: str, content: str) -> str:
    """Overwrite an existing file with new content."""
    p = Path(path)
    if not p.exists():
        return f"{path} does not exist; use create_file."
    p.write_text(content)
    return f"Wrote {path}."


@tool
def create_file(path: str, content: str = "") -> str:
    """Create a new file, failing if it already exists."""
    p = Path(path)
    if p.exists():
        return f"{path} already exists; use write_file."
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return f"Created {path}."


@tool
def delete_file(path: str) -> str:
    """Delete a file."""
    Path(path).unlink()
    return f"Deleted {path}."


@tool
def list_files(path: str) -> str:
    """List files in a directory."""
    p = Path(path)
    if not p.is_dir():
        return f"{path} is not a directory."
    files = [f.name for f in p.iterdir() if f.is_file()]
    return "\n".join(files) if files else "No files found."


TOOLS = [read_file, write_file, create_file, delete_file, list_files]
