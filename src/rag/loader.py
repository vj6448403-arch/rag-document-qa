"""Load plain-text / markdown documents from a folder."""
from pathlib import Path

SUPPORTED = {".txt", ".md"}


def load_documents(folder: str | Path) -> list[dict]:
    """Return a list of {"source": filename, "text": content} dicts."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Document folder not found: {folder}")
    docs = []
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() in SUPPORTED and path.is_file():
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
            if text:
                docs.append({"source": str(path.relative_to(folder)), "text": text})
    return docs
