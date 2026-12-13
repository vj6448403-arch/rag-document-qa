import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag import RAGPipeline  # noqa: E402
from rag.chunker import chunk_text  # noqa: E402

DOCS = Path(__file__).resolve().parents[1] / "data" / "docs"


def test_chunks_are_whole_sentences_with_overlap():
    text = " ".join(f"Sentence number {i} has some words." for i in range(20))
    chunks = chunk_text(text, chunk_size=20, overlap=1)
    assert len(chunks) > 1
    assert all(c.endswith(".") for c in chunks)
    assert chunks[0].split(". ")[-1] in chunks[1]


def test_chunk_invalid_args():
    with pytest.raises(ValueError):
        chunk_text("a b c", chunk_size=0)


@pytest.mark.parametrize("question,expected_source", [
    ("What does TF-IDF do?", "chunking_and_retrieval.md"),
    ("Which metrics measure retrieval quality?", "evaluating_rag.md"),
    ("What are the stages of a RAG pipeline?", "what_is_rag.md"),
])
def test_retrieves_correct_source(question, expected_source, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    result = RAGPipeline(str(DOCS), top_k=2).ask(question)
    assert expected_source in result["sources"]
    assert result["answer"]


def test_unrelated_question_says_unknown(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    result = RAGPipeline(str(DOCS)).ask("zzzz qqqq")
    assert "don't know" in result["answer"].lower()
