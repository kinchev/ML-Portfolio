# RAG Reliability Lab

A small, reproducible document question-answering system. It turns a single-question RAG prototype into a measurable service: document ingestion, lexical or dense retrieval, cited answers, explicit refusal, HTTP API, evaluation, and CI.

The included support knowledge base is **synthetic demonstration data**. It does not describe a real company's policies. Replace it with permitted documents and a larger labelled evaluation set before presenting results as evidence for a real domain.

## Architecture

```mermaid
flowchart LR
    D[Markdown, text, PDF] --> C[Source-labelled chunks]
    C --> R[TF-IDF or dense retrieval]
    Q[Question] --> R
    R --> A[Extractive baseline or Ollama]
    A --> V[Citation check and refusal]
    V --> H[CLI and FastAPI]
    E[Labelled questions] --> M[Recall, MRR, answer checks]
    R --> M
    V --> M
```

## Quick start

From this directory, use Python 3.11 or newer:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
rag-lab eval
rag-lab eval --evals evals/paraphrases.jsonl
rag-lab ask 'How long does an export link remain valid?'
uvicorn rag_reliability.api:app --reload
```

Visit `http://127.0.0.1:8000/docs` for the API explorer. The API also exposes `GET /health` and `POST /ask`.

For dense retrieval, install `python -m pip install -e '.[dense,dev]'` and pass `--mode dense`. The first run downloads the embedding model. It runs on CPU so it can share a computer with a GPU-backed local language model.

For local generation, run Ollama with a model installed, then set `OLLAMA_MODEL` if needed:

```bash
ollama pull qwen2.5-coder:7b
rag-lab ask 'How long does an export link remain valid?' --backend ollama
rag-lab eval --evals evals/paraphrases.jsonl --backend ollama
```

You can point the CLI or API at your own document folder. Use `rag-lab eval --docs /path/to/documents --evals /path/to/questions.jsonl` or set `RAG_DOCS=/path/to/documents` for the API. For PDF scans without a text layer, OCR is required before ingestion.

## Measured baseline

Results on 11 October 2026, using the bundled synthetic documents. `questions.jsonl` was used during development; the additional `paraphrases.jsonl` set probes wording changes and unsupported questions.

| Set / answer method | Retrieval recall@3 | MRR@3 | Phrase + citation accuracy | Refusal rate on unsupported questions |
| --- | ---: | ---: | ---: | ---: |
| Development / extractive | 100% (14/14) | 0.952 | 100% (14/14) | 100% (2/2) |
| Paraphrases / extractive | 100% (12/12) | 0.958 | 41.7% (5/12) | 0% (0/2) |
| Paraphrases / dense retrieval + extractive | 100% (12/12) | 1.000 | 50% (6/12) | 0% (0/2) |
| Paraphrases / Ollama Qwen 2.5 Coder 7B | 100% (12/12) | 0.958 | 66.7% (8/12) | 100% (2/2) |

The answer metric checks required phrases and that the cited document is the expected one. It is a deliberately narrow proxy: a valid paraphrase can fail the phrase check, while an answer containing the right phrase could still be misleading. The two unsupported questions are too few to establish a reliable refusal rate. Local model output can vary between runs.

The key finding is that retrieving the right document is insufficient. The extractive baseline often chooses the wrong sentence, and local generation sometimes omits citations or refuses answerable questions. Citation markers are checked syntactically; the code does not prove that every claim is supported by its citation.

## Engineering decisions and limits

- The default TF-IDF path is quick, free, and reproducible. Dense embeddings are optional so the baseline works without a model download.
- The extractive answerer makes failures easy to inspect. Ollama is optional and requires no hosted API key.
- An answer without a valid source marker is refused. This increases false refusals when the model answers without citing.
- The index is rebuilt at startup and held in memory. Add persistent indexing before using a larger corpus.
- The existing multi-megabyte astrology PDF can be ingested locally, but it takes tens of seconds to index and the sample Surya question was refused; this has not been evaluated as a separate domain benchmark.
- The API serves demo data without authentication or rate limiting. Add those before deploying it for external users.
- The demo set is small and synthetic. The next step is to add domain data and a final untouched evaluation set.

## Checks

```bash
python -m pytest -q
rag-lab eval --min-recall 0.85 --min-answer 0.85
docker build -t rag-reliability .
docker run --rm -p 8000:8000 rag-reliability
```

The CI job runs unit/API checks and the development retrieval gate. The paraphrase results are reported separately so remaining failures stay visible.

Libraries used: [FastAPI](https://fastapi.tiangolo.com/tutorial/first-steps/), [Sentence Transformers](https://www.sbert.net/docs/cross_encoder/usage/usage.html), and [Ollama's generate API](https://docs.ollama.com/api/generate).
