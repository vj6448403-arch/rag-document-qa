"""Ties loading, chunking, retrieval and generation together."""
from .chunker import chunk_documents
from .generator import generate_answer
from .loader import load_documents
from .retriever import TfidfRetriever


class RAGPipeline:
    def __init__(self, docs_folder: str, chunk_size: int = 80, overlap: int = 1, top_k: int = 3):
        self.top_k = top_k
        docs = load_documents(docs_folder)
        if not docs:
            raise ValueError(f"No .txt or .md documents found in {docs_folder}")
        self.retriever = TfidfRetriever(chunk_documents(docs, chunk_size, overlap))

    def ask(self, question: str) -> dict:
        passages = self.retriever.search(question, self.top_k)
        return {
            "question": question,
            "answer": generate_answer(question, passages),
            "sources": sorted({p["source"] for p in passages}),
            "passages": passages,
        }
