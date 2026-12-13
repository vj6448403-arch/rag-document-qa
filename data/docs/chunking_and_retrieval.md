# Chunking and Retrieval

Chunking means cutting long documents into smaller pieces. Chunks that are too large dilute the meaning and waste prompt space, while chunks that are too small lose context. Overlapping chunks help because a sentence that sits on a boundary still appears whole in at least one chunk.

TF-IDF scores a word higher when it appears often in a chunk but rarely across all chunks. Cosine similarity then compares the question vector with every chunk vector. Dense retrieval uses neural embeddings instead, which can match meaning even when the exact words differ. Many production systems combine both approaches, known as hybrid search.
