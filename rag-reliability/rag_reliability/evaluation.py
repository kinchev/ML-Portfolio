"""Retrieval evaluation, independent of a generative model."""

import json
import re
from pathlib import Path

from .retrieval import DenseIndex, TfidfIndex
from .service import QAService


def load_cases(cases_path: Path) -> list[dict]:
    return [json.loads(line) for line in cases_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate(index: TfidfIndex | DenseIndex, cases_path: Path, k: int = 3) -> dict:
    cases = load_cases(cases_path)
    answerable = [case for case in cases if case["expected_source"] is not None]
    if not answerable:
        raise ValueError("Evaluation set needs at least one answerable question")
    reciprocal_ranks: list[float] = []
    failures: list[dict] = []
    for case in answerable:
        hits = index.search(case["question"], k=k)
        rank = next((i for i, hit in enumerate(hits, 1) if hit.chunk.source == case["expected_source"]), None)
        reciprocal_ranks.append(1 / rank if rank else 0)
        if rank is None:
            failures.append({"question": case["question"], "expected_source": case["expected_source"],
                             "retrieved": [hit.chunk.source for hit in hits]})
    unanswerable = [case for case in cases if case["expected_source"] is None]
    return {
        "questions": len(cases),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "recall_at_k": sum(value > 0 for value in reciprocal_ranks) / len(answerable),
        "mrr_at_k": sum(reciprocal_ranks) / len(answerable),
        "k": k,
        "failures": failures,
        "note": "Retrieval metrics do not measure factual correctness of generated answers.",
    }


def evaluate_answers(
    service: QAService,
    cases_path: Path,
    backend: str = "extractive",
    ollama_model: str = "qwen2.5-coder:7b",
    ollama_url: str = "http://localhost:11434",
) -> dict:
    """Check expected facts, cited source, and abstentions."""
    cases = load_cases(cases_path)
    answerable = [case for case in cases if case["expected_source"] is not None]
    unanswerable = [case for case in cases if case["expected_source"] is None]
    if not answerable:
        raise ValueError("Evaluation set needs at least one answerable question")
    correct = 0
    refusals = 0
    failures: list[dict] = []
    for case in answerable:
        result = service.ask(case["question"], backend=backend,
                             ollama_model=ollama_model, ollama_url=ollama_url)
        cited_ranks = {int(number) for number in re.findall(r"\[(\d+)\]", result.answer)}
        cited_sources = {result.sources[rank - 1].chunk.source for rank in cited_ranks
                         if 1 <= rank <= len(result.sources)}
        facts_present = all(phrase.lower() in result.answer.lower()
                            for phrase in case.get("expected_phrases", []))
        passed = not result.abstained and facts_present and case["expected_source"] in cited_sources
        correct += int(passed)
        if not passed:
            failures.append({"question": case["question"], "answer": result.answer,
                             "expected_source": case["expected_source"],
                             "expected_phrases": case.get("expected_phrases", [])})
    for case in unanswerable:
        result = service.ask(case["question"], backend=backend,
                             ollama_model=ollama_model, ollama_url=ollama_url)
        refusals += int(result.abstained)
        if not result.abstained:
            failures.append({"question": case["question"], "answer": result.answer,
                             "expected": "abstain"})
    return {
        "backend": backend,
        "fact_and_citation_accuracy": correct / len(answerable),
        "abstention_rate": refusals / len(unanswerable) if unanswerable else None,
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "failures": failures,
        "note": "Phrase checks are a small demo-set proxy, not a full factuality or safety evaluation.",
    }
