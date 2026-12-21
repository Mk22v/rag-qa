"""Search local documents, optionally requesting a cited Gemini or Ollama answer."""

import argparse
import json
import sys
from pathlib import Path

from rag.documents import DEFAULT_DIR, load_documents
from rag.qa import BACKENDS, ask, location
from rag.retrieval import METHODS, Index


def render(result):
    if result["message"]:
        print(result["message"])
    if result["answer"]:
        print(result["answer"])
        for entry in result["evidence"]:
            print(f"{location(entry)}\n  {entry['quote']}")
    if result["unmatched_terms"]:
        print("Terms missing from the index: " + ", ".join(result["unmatched_terms"]))
    if result["passages"]:
        print("\nRelated passages")
        for passage in result["passages"]:
            print(f"\n{location(passage)} · similarity {passage['score']:.3f}\n{passage['text']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--docs", type=Path, default=DEFAULT_DIR, help="A directory of TXT, PDF or DOCX documents."
    )
    parser.add_argument("--question", "-q", help="Ask once instead of starting a session.")
    parser.add_argument(
        "--backend",
        choices=BACKENDS,
        default="extractive",
        help="Default local search. Gemini sends the question and retrieved text to Google.",
    )
    parser.add_argument("--retriever", choices=METHODS, default="tfidf")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--json", action="store_true", help="One JSON response. Requires --question."
    )
    opts = parser.parse_args(argv)
    if opts.json and opts.question is None:
        parser.error("--json requires --question")
    if opts.question is not None and not opts.question.strip():
        parser.error("Provide a nonempty --question")
    if not 1 <= opts.top_k <= 20:
        parser.error("Use --top-k between 1 and 20.")
    try:
        docs, notes = load_documents(opts.docs)
        for note in notes:
            print(note, file=sys.stderr)
        index = Index(docs, method=opts.retriever)
    except (ValueError, OSError) as e:
        parser.error(str(e))
    if opts.backend == "gemini":
        print("Gemini mode sends the question and retrieved text to Google.", file=sys.stderr)
    if opts.question is None:
        print(f"Indexed {len(index.chunks)} passages · {opts.retriever} · {opts.backend}")
    while True:
        if opts.question is None:
            try:
                question = input("\nAsk a question (or quit): ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if question.casefold() in {"quit", "exit"}:
                break
            if not question:
                continue
        else:
            question = opts.question
        result = ask(index, question, opts.backend, opts.top_k)
        if opts.json:
            print(json.dumps(result, ensure_ascii=True))
        else:
            render(result)
        if opts.question is not None:
            return 1 if result["status"] in {"invalid_evidence", "provider_error"} else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
