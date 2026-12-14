"""Answer generation. Uses an LLM when an API key is set, otherwise an extractive fallback."""
import json
import os
import re
import urllib.request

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


def _openai_compatible_answer(prompt: str) -> str:
    """Call any OpenAI-compatible /v1/chat/completions endpoint (e.g. a local FreeLLMAPI proxy).

    Configure with FREELLMAPI_BASE_URL (e.g. http://localhost:3001/v1), FREELLMAPI_KEY
    and optionally FREELLMAPI_MODEL. Uses only the standard library.
    """
    base = os.environ["FREELLMAPI_BASE_URL"].rstrip("/")
    payload = {
        "model": os.getenv("FREELLMAPI_MODEL", "auto"),
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 500,
    }
    headers = {"Content-Type": "application/json"}
    if os.getenv("FREELLMAPI_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['FREELLMAPI_KEY']}"
    req = urllib.request.Request(f"{base}/chat/completions", json.dumps(payload).encode(), headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)["choices"][0]["message"]["content"].strip()


def _anthropic_answer(prompt: str, model: str) -> str:
    import anthropic

    client = anthropic.Anthropic()
    msg = client.messages.create(model=model, max_tokens=500, messages=[{"role": "user", "content": prompt}])
    return msg.content[0].text.strip()


def generate_answer(question: str, passages: list[dict], model: str = "claude-sonnet-5-5") -> str:
    """Pick a backend: FreeLLMAPI proxy -> Anthropic -> offline extractive fallback."""
    if not passages:
        return "I don't know based on the provided documents."
    prompt = build_prompt(question, passages)
    try:
        if os.getenv("FREELLMAPI_BASE_URL"):
            return _openai_compatible_answer(prompt)
        if os.getenv("ANTHROPIC_API_KEY"):
            return _anthropic_answer(prompt, model)
    except Exception as exc:  # network / key problems -> graceful fallback
        return f"(LLM unavailable: {exc})\n" + extractive_answer(question, passages)
    return extractive_answer(question, passages)
