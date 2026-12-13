# What is RAG?

Retrieval-Augmented Generation (RAG) combines a search step with a language model. Instead of relying only on what the model memorised during training, the system first retrieves relevant passages from your own documents and then asks the model to answer using those passages. This reduces hallucinations and lets the model use private or up-to-date information.

A typical RAG pipeline has four stages. First, documents are loaded and split into small chunks. Second, the chunks are indexed so they can be searched quickly, using either keyword methods such as TF-IDF or dense embeddings stored in a vector database. Third, the user's question is used to retrieve the most similar chunks. Fourth, the retrieved chunks are placed into a prompt and the language model writes the final answer with citations.
