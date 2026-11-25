import argparse
import json

from common.paths import project_path
from .config import Settings
from .dialogue import Dialogue
from .providers import TextProvider
from .retrieval import Retriever


def main():
    parser = argparse.ArgumentParser(description="Semester education Q&A console")
    parser.add_argument("--question")
    parser.add_argument("--no-rag", action="store_true")
    parser.add_argument("--retrieve-only", action="store_true", help="Inspect evidence without calling an LLM")
    args = parser.parse_args()
    settings = Settings.environment()
    retriever = Retriever(project_path(settings.corpus), project_path(settings.index)) if settings.rag and not args.no_rag or args.retrieve_only else None
    if args.retrieve_only:
        if not args.question:
            parser.error("retrieve-only requires --question")
        print(json.dumps(retriever.search(args.question, threshold=settings.threshold), indent=2, ensure_ascii=False))
        return
    dialogue = Dialogue(TextProvider(settings.provider, settings.model), retriever, settings.rag and not args.no_rag, settings.threshold)
    if args.question:
        print(json.dumps(dialogue.answer(args.question), indent=2, ensure_ascii=False))
        return
    print("Education Q&A. /reset starts a new session; /quit ends it.")
    while True:
        try:
            question = input("You: ")
            if question == "/quit":
                break
            if question == "/reset":
                dialogue.reset()
                continue
            print(json.dumps(dialogue.answer(question), indent=2, ensure_ascii=False))
        except (EOFError, KeyboardInterrupt):
            break
        except Exception as exc:
            print(f"Turn failed ({type(exc).__name__}); check local configuration/network and retry.")


if __name__ == "__main__":
    main()
