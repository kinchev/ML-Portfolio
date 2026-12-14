"""Ask questions and run the retrieval benchmark from a shell."""

import argparse
import json
import os
from pathlib import Path

from .api import DEFAULT_DOCS
from .evaluation import evaluate, evaluate_answers
from .service import QAService

DEFAULT_EVALS = Path(__file__).resolve().parents[1] / "evals" / "questions.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(description="Measured, citation-aware document QA")
    parser.add_argument("command", choices=["ask", "eval"])
    parser.add_argument("question", nargs="?")
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS)
    parser.add_argument("--mode", choices=["tfidf", "dense"], default="tfidf")
    parser.add_argument("--backend", choices=["extractive", "ollama"], default="extractive")
    parser.add_argument("--evals", type=Path, default=DEFAULT_EVALS)
    parser.add_argument("--min-recall", type=float, default=None)
    parser.add_argument("--min-answer", type=float, default=None)
    args = parser.parse_args()

    service = QAService(args.docs, mode=args.mode)
    if args.command == "ask":
        if not args.question:
            parser.error("ask requires a question")
        result = service.ask(
            args.question,
            backend=args.backend,
            ollama_model=os.environ.get("OLLAMA_MODEL", "qwen2.5-coder:7b"),
            ollama_url=os.environ.get("OLLAMA_URL", "http://localhost:11434"),
        )
        print(json.dumps({
            "answer": result.answer,
            "abstained": result.abstained,
            "sources": [{"source": hit.chunk.source, "score": round(hit.score, 4)} for hit in result.sources],
        }, indent=2))
    else:
        report = {
            "retrieval": evaluate(service.index, args.evals),
            "answers": evaluate_answers(
                service, args.evals, backend=args.backend,
                ollama_model=os.environ.get("OLLAMA_MODEL", "qwen2.5-coder:7b"),
                ollama_url=os.environ.get("OLLAMA_URL", "http://localhost:11434"),
            ),
        }
        print(json.dumps(report, indent=2))
        if args.min_recall is not None and report["retrieval"]["recall_at_k"] < args.min_recall:
            raise SystemExit(1)
        if args.min_answer is not None and report["answers"]["fact_and_citation_accuracy"] < args.min_answer:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
