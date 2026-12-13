# RAG Document Q&A

A small, readable **Retrieval-Augmented Generation (RAG)** pipeline in Python. It answers questions about your own `.txt` / `.md` documents and cites the files it used.

It runs **offline with no API key** (extractive answers). Set `ANTHROPIC_API_KEY` and it uses an LLM to write the answer from the retrieved passages.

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

Optional LLM answers:

```bash
export ANTHROPIC_API_KEY=your_key
python src/main.py -q "How do I evaluate retrieval?"
```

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

Python, scikit-learn, Anthropic API (optional), pytest

## Author

[Vaishnavi Jain](https://github.com/vj6448403-arch) · [LinkedIn](https://www.linkedin.com/in/vaishnavi-jain-27264537b)
