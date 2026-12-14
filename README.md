# RAG Document Q&A

A small, readable **Retrieval-Augmented Generation (RAG)** pipeline in Python. It answers questions about your own `.txt` / `.md` documents and cites the files it used.

It runs **offline with no API key** (extractive answers). Connect an LLM and it writes the answer from the retrieved passages. Supported backends, in priority order:

1. **FreeLLMAPI** (or any OpenAI-compatible endpoint), via `FREELLMAPI_BASE_URL`
2. **Anthropic API**, via `ANTHROPIC_API_KEY`
3. **Offline fallback**: returns the best-matching sentence

## How it works

```
documents --> chunker --> TF-IDF index
                              |
question --> retriever (cosine similarity, top-k) --> prompt --> answer + sources
```

| Stage | File | What it does |
|---|---|---|
| Load | `src/rag/loader.py` | Reads `.txt` and `.md` files from a folder |
| Chunk | `src/rag/chunker.py` | Groups whole sentences into overlapping chunks |
| Retrieve | `src/rag/retriever.py` | TF-IDF (unigrams + bigrams) with cosine similarity |
| Generate | `src/rag/generator.py` | LLM answer if `ANTHROPIC_API_KEY` is set, otherwise best-matching sentence |
| Orchestrate | `src/rag/pipeline.py` | `RAGPipeline.ask(question)` returns answer, sources and passages |

## Quick start

```bash
git clone https://github.com/vj6448403-arch/rag-document-qa.git
cd rag-document-qa
pip install -r requirements.txt

python src/main.py -q "What is TF-IDF?"     # one question
python src/main.py                           # interactive mode
python src/main.py --docs path/to/your/docs  # use your own documents
```

### Optional: LLM answers

**Option A: FreeLLMAPI (free-tier proxy).** [FreeLLMAPI](https://github.com/tashfeenahmed/freellmapi) by tashfeenahmed (MIT license) is a self-hosted proxy that exposes several free LLM tiers behind one OpenAI-compatible `/v1` endpoint. Run it following its README, add your provider keys in its dashboard, then:

```bash
export FREELLMAPI_BASE_URL=http://localhost:3001/v1   # your FreeLLMAPI address
export FREELLMAPI_KEY=your_proxy_key                  # if your proxy requires one
export FREELLMAPI_MODEL=auto                          # optional; check its docs for model names
python src/main.py -q "How do I evaluate retrieval?"
```

This project only calls the proxy over HTTP. It does not include FreeLLMAPI's code. Free tiers have rate limits and each provider's own terms apply; keep it for personal and learning use.

**Option B: Anthropic API.**

```bash
export ANTHROPIC_API_KEY=your_key
python src/main.py -q "How do I evaluate retrieval?"
```

If the chosen LLM is unreachable, the app falls back to the offline answer instead of crashing.

## Use it from Python

```python
import sys; sys.path.insert(0, "src")
from rag import RAGPipeline

rag = RAGPipeline("data/docs", top_k=3)
result = rag.ask("Why use overlapping chunks?")
print(result["answer"], result["sources"])
```

## Tests

```bash
pytest -q
```

## Limitations and next steps

- TF-IDF matches words, not meaning. Next step: dense embeddings plus a vector store (FAISS or Chroma) and hybrid search.
- Only `.txt` and `.md` files. Next step: PDF loading.
- The offline answer is a single best sentence; the LLM mode gives fuller answers.
- Add a retrieval evaluation script (recall@k) with a small question set.

## Tech stack

Python, scikit-learn, FreeLLMAPI / Anthropic API (optional), pytest

## Author

[Vaishnavi Jain](https://github.com/vj6448403-arch) · [LinkedIn](https://www.linkedin.com/in/vaishnavi-jain-27264537b)
