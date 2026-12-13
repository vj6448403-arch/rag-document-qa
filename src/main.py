"""Command-line interface: python src/main.py --docs data/docs"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from rag import RAGPipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask questions about your documents (RAG).")
    parser.add_argument("--docs", default="data/docs", help="folder with .txt / .md files")
    parser.add_argument("--question", "-q", help="ask one question and exit")
    parser.add_argument("--top-k", type=int, default=3, help="passages to retrieve")
    args = parser.parse_args()

    rag = RAGPipeline(args.docs, top_k=args.top_k)

    def show(question: str) -> None:
        result = rag.ask(question)
        print(f"\nAnswer: {result['answer']}")
        print(f"Sources: {', '.join(result['sources']) or 'none'}\n")

    if args.question:
        show(args.question)
        return
    print("RAG Q&A ready. Type a question, or 'exit' to quit.")
    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"exit", "quit"}:
            break
        if question:
            show(question)


if __name__ == "__main__":
    main()
