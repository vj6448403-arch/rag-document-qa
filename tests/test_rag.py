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


def test_freellmapi_backend(monkeypatch):
    """A fake OpenAI-compatible server stands in for a FreeLLMAPI proxy."""
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen["path"], seen["auth"], seen["prompt"] = self.path, self.headers.get("Authorization"), body["messages"][0]["content"]
            out = json.dumps({"choices": [{"message": {"content": "proxy answer"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("FREELLMAPI_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("FREELLMAPI_KEY", "test-key")
    result = RAGPipeline(str(DOCS)).ask("What does TF-IDF do?")
    server.shutdown()
    assert result["answer"] == "proxy answer"
    assert seen["path"] == "/v1/chat/completions"
    assert seen["auth"] == "Bearer test-key"
    assert "Context:" in seen["prompt"]


def test_unreachable_proxy_falls_back(monkeypatch):
    monkeypatch.setenv("FREELLMAPI_BASE_URL", "http://127.0.0.1:9/v1")
    result = RAGPipeline(str(DOCS)).ask("What does TF-IDF do?")
    assert "LLM unavailable" in result["answer"]
