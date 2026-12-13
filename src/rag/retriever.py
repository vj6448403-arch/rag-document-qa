"""TF-IDF retriever: finds the chunks most similar to a question."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TfidfRetriever:
    def __init__(self, chunks: list[dict]):
        if not chunks:
            raise ValueError("No chunks to index")
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(c["text"] for c in chunks)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """Return the top_k chunks with a similarity `score` (0 = unrelated)."""
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]
        ranked = scores.argsort()[::-1][:top_k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in ranked if scores[i] > 0]
