"""Run fixed diagnostic and held-out sets. No generation or network access by default."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import statistics
from pathlib import Path
from time import perf_counter

from rag.documents import DEFAULT_DIR, read_file
from rag.qa import BACKENDS, ask, validate
from rag.retrieval import METHODS, Index

EVAL = Path(__file__).resolve().parent / "eval"


def dataset(split):
    cases = [
        json.loads(line)
        for line in (EVAL / "questions.jsonl").read_text(encoding="utf8").splitlines()
    ]
    cases = [c for c in cases if c["split"] == split]
    # Never include extra files a user put in documents/ in a provider evaluation.
    paths = [DEFAULT_DIR / name for name in ("machine_learning_basics.txt", "python_basics.txt")]
    if split == "held-out":
        paths.extend(
            EVAL / "documents" / name for name in ("evaluation_notes.txt", "serving_notes.txt")
        )
    docs = []
    for path in paths:
        sources, notes = read_file(path.name, path.read_bytes())
        if notes:
            raise ValueError(notes)
        docs.extend(sources)
    bodies = {s.name: s.text for s in docs}
    for c in cases:
        for e in c["evidence"]:
            if bodies[e["source"]][e["start"] : e["end"]] != e["quote"]:
                raise ValueError(f"Fixture no longer matches {c['id']}")
    return docs, cases


def covered(case, items):
    return bool(case["evidence"]) and all(
        any(
            p["source"] == e["source"] and p["start"] <= e["start"] and p["end"] >= e["end"]
            for p in items
        )
        for e in case["evidence"]
    )


def reviewed_examples():
    """Exercise the quote validator on fixed examples with human support labels."""
    docs, cases = dataset("diagnostic")
    index = Index(docs)
    questions = {c["id"]: c["question"] for c in cases}
    examples = json.loads((EVAL / "citation_examples.json").read_text(encoding="utf8"))
    verified = supported = 0
    for row in examples:
        hits = index.search(questions[row["question"]])
        hit = next((h for h in hits if row["quote"] in h.passage.text), None)
        if hit:
            claim = {"id": hit.id, "text": row["claim"], "quote": row["quote"]}
            validate(json.dumps({"claims": [claim]}), hits)
            verified += 1
            supported += row["supported"]
    return {
        "fixture_count": len(examples),
        "quotes_verified": verified,
        "claims_supported": supported,
    }


def compare(split, backend="extractive"):
    docs, cases = dataset(split)
    digest = hashlib.sha256(json.dumps([(s.name, s.text) for s in docs]).encode()).hexdigest()[:12]
    supported = {c["id"] for c in cases if c["evidence"]}
    n_absent = len(cases) - len(supported)
    summary = {
        "split": split,
        "corpus": digest,
        "documents": len(docs),
        "answerable": len(supported),
        "unsupported": n_absent,
        "methods": {},
    }
    baseline = set()
    for method in METHODS:
        start = perf_counter()
        index = Index(docs, method=method)
        build_ms = (perf_counter() - start) * 1000
        hits1, hits3 = set(), set()
        latencies = []
        unsupported_passages = unsupported_answers = guarded = errors = 0
        results, declined = [], []
        for case in cases:
            q = case["question"]
            start = perf_counter()
            passages = [h.record() for h in index.search(q, 3)]
            latencies.append((perf_counter() - start) * 1000)
            if covered(case, passages[:1]):
                hits1.add(case["id"])
            if covered(case, passages):
                hits3.add(case["id"])
            result = ask(index, q, backend, 3)
            if not case["evidence"]:
                unsupported_passages += bool(passages)
                unsupported_answers += bool(result["answer"])
                guarded += result["status"] == "insufficient_evidence"
            elif result["status"] == "insufficient_evidence":
                declined.append(case["id"])
            errors += result["status"] in {"provider_error", "invalid_evidence"}
            if backend != "extractive":
                results.append(
                    {"id": case["id"], "status": result["status"], "citations": result["evidence"]}
                )
        if method == "tfidf":
            baseline = hits3
        row = {
            "coverage_1": len(hits1),
            "coverage_3": len(hits3),
            "missed": sorted(supported - hits3),
            "improved": sorted(hits3 - baseline),
            "regressed": sorted(baseline - hits3),
            "unsupported_with_passages": unsupported_passages,
            "unsupported_flagged": guarded,
            "answerable_flagged": declined,
            "unsupported_answered": unsupported_answers if backend != "extractive" else None,
            "errors": errors,
            "index_ms": round(build_ms, 2),
            "median_search_ms": round(statistics.median(latencies), 3),
        }
        if results:
            row["for_human_review"] = results
        summary["methods"][method] = row
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=BACKENDS,
        default="extractive",
        help="Optional end-to-end run. Gemini sends bundled text to Google and may incur charges.",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    config = {
        "platform": platform.system() + " " + platform.machine(),
        "python": platform.python_version(),
        "scikit-learn": importlib.metadata.version("scikit-learn"),
        "backend": args.backend,
        "chunk_size": 500,
        "overlap": 100,
        "k": 3,
        "hand_labeled_examples": reviewed_examples(),
    }
    reports = [compare(split, args.backend) for split in ("diagnostic", "held-out")]
    if args.json:
        print(json.dumps({"config": config, "reports": reports}, indent=2))
        return
    print(config)
    for report in reports:
        print(
            report["split"],
            report["corpus"],
            "answerable",
            report["answerable"],
            "unsupported",
            report["unsupported"],
        )
        for method, row in report["methods"].items():
            print(method, {k: v for k, v in row.items() if k != "for_human_review"})
    if args.backend != "extractive":
        print(
            "Use --json to inspect the claim and quote pairs. Human review is needed for entailment."
        )


if __name__ == "__main__":
    main()
