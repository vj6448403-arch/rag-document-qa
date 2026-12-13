# Evaluating a RAG System

Evaluation looks at two parts separately. Retrieval quality asks whether the correct passage appears in the top results; common metrics are recall at k and mean reciprocal rank. Answer quality asks whether the final answer is faithful to the retrieved context and actually addresses the question.

Typical failures include retrieving the wrong chunk, chunks that cut off the needed sentence, and models that ignore the context and answer from memory. Keeping a small test set of questions with known answers makes it easy to catch regressions when you change the chunk size or the retriever.
