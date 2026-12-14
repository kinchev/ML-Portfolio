from pathlib import Path

from fastapi.testclient import TestClient

from rag_reliability.api import create_app
from rag_reliability.corpus import chunk_text, load_chunks
from rag_reliability.evaluation import evaluate
from rag_reliability.retrieval import TfidfIndex
from rag_reliability.service import QAService, REFUSAL


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "demo_docs"


def test_chunking_is_bounded_and_keeps_source():
    chunks = chunk_text("guide.md", "one two three four five " * 80, max_chars=120, overlap_words=3)
    assert len(chunks) > 1
    assert all(len(chunk.text) <= 120 and chunk.source == "guide.md" for chunk in chunks)
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)


def test_retrieval_benchmark_and_refusal():
    index = TfidfIndex(load_chunks(DOCS))
    report = evaluate(index, ROOT / "evals" / "questions.jsonl")
    assert report["answerable"] == 14
    assert report["recall_at_k"] >= 0.85
    service = QAService(DOCS)
    result = service.ask("Who is the company CEO?")
    assert result.abstained and result.answer == REFUSAL


def test_api_returns_source_and_validates_input():
    client = TestClient(create_app(DOCS))
    health = client.get("/health")
    assert health.status_code == 200 and health.json()["chunks"] >= 7
    response = client.post("/ask", json={"question": "How long is the export link valid?"})
    assert response.status_code == 200
    payload = response.json()
    assert not payload["abstained"]
    assert payload["sources"][0]["source"] == "data_export.md"
    assert "[1]" in payload["answer"]
    assert client.post("/ask", json={"question": "x"}).status_code == 422
