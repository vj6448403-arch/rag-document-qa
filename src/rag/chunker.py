"""Split documents into overlapping, sentence-aligned chunks."""
import re


def _sentences(text: str) -> list[str]:
    text = re.sub(r"^#+\s.*$", "", text, flags=re.M)  # drop markdown headings
    text = " ".join(text.split())
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s]


def chunk_text(text: str, chunk_size: int = 80, overlap: int = 1) -> list[str]:
    """Group whole sentences into chunks of about `chunk_size` words.

    `overlap` is the number of trailing sentences repeated at the start of the next chunk,
    so a fact on a boundary still appears intact in at least one chunk.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")
    sentences = _sentences(text)
    chunks, current = [], []
    for sentence in sentences:
        words = sum(len(s.split()) for s in current)
        if current and words + len(sentence.split()) > chunk_size:
            chunks.append(" ".join(current))
            current = current[-overlap:] if overlap else []
        current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_documents(docs: list[dict], chunk_size: int = 80, overlap: int = 1) -> list[dict]:
    """Chunk every document, keeping the source name for citations."""
    out = []
    for doc in docs:
        for i, piece in enumerate(chunk_text(doc["text"], chunk_size, overlap)):
            out.append({"source": doc["source"], "chunk_id": i, "text": piece})
    return out
