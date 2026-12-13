"""Answer generation. Uses an LLM when an API key is set, otherwise an extractive fallback."""
import os
import re

PROMPT = """Answer the question using ONLY the context below. If the answer is not in the
context, say you don't know. Mention the source file names you used.

Context:
{context}

Question: {question}
Answer:"""


def build_prompt(question: str, passages: list[dict]) -> str:
    context = "\n\n".join(f"[{p['source']}] {p['text']}" for p in passages)
    return PROMPT.format(context=context, question=question)


def extractive_answer(question: str, passages: list[dict]) -> str:
    """No-LLM fallback: return the sentence from the best passages that best matches the question."""
    stop = {"what", "is", "are", "the", "a", "an", "of", "to", "in", "do", "does", "how", "i", "and", "or", "for", "which", "can"}
    q_words = set(re.findall(r"\w+", question.lower())) - stop
    best, best_score = "", 0
    for p in passages:
        for sentence in re.split(r"(?<=[.!?])\s+", p["text"]):
            score = len(q_words & set(re.findall(r"\w+", sentence.lower())))
            if score > best_score:
                best, best_score = sentence.strip(), score
    return best or "I don't know based on the provided documents."


def generate_answer(question: str, passages: list[dict], model: str = "claude-sonnet-5-5") -> str:
    if not passages:
        return "I don't know based on the provided documents."
    if os.getenv("ANTHROPIC_API_KEY"):
        try:
            import anthropic

            client = anthropic.Anthropic()
            msg = client.messages.create(
                model=model,
                max_tokens=500,
                messages=[{"role": "user", "content": build_prompt(question, passages)}],
            )
            return msg.content[0].text.strip()
        except Exception as exc:  # network / key problems -> graceful fallback
            return f"(LLM unavailable: {exc})\n" + extractive_answer(question, passages)
    return extractive_answer(question, passages)
