"""HTTP interface. Run: uvicorn rag_reliability.api:app --reload"""

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .service import QAService

DEFAULT_DOCS = Path(__file__).resolve().parents[1] / "data" / "demo_docs"


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    k: int = Field(default=3, ge=1, le=10)
    backend: str = Field(default="extractive", pattern="^(extractive|ollama)$")


class SourceResponse(BaseModel):
    id: str
    source: str
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    abstained: bool
    sources: list[SourceResponse]


def create_app(documents: Path | None = None, retrieval_mode: str = "tfidf") -> FastAPI:
    app = FastAPI(title="RAG Reliability Lab", version="0.1.0")
    document_path = documents or Path(os.environ.get("RAG_DOCS", DEFAULT_DOCS))
    service = QAService(document_path, mode=retrieval_mode)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "chunks": len(service.index.chunks), "retrieval_mode": service.mode}

    @app.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> AskResponse:
        try:
            result = service.ask(
                request.question,
                k=request.k,
                backend=request.backend,
                ollama_model=os.environ.get("OLLAMA_MODEL", "qwen2.5-coder:7b"),
                ollama_url=os.environ.get("OLLAMA_URL", "http://localhost:11434"),
            )
        except Exception as exc:
            if request.backend == "ollama":
                raise HTTPException(status_code=502, detail=f"Ollama generation failed: {exc}") from exc
            raise
        return AskResponse(
            answer=result.answer,
            abstained=result.abstained,
            sources=[
                SourceResponse(id=hit.chunk.chunk_id, source=hit.chunk.source,
                               score=round(hit.score, 4), text=hit.chunk.text)
                for hit in result.sources
            ],
        )

    return app


app = create_app()
