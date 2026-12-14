# Machine Learning Portfolio

Projects by [Kristian Kinchev](https://github.com/kinchev), a finance student learning machine learning by building and measuring small systems.

| Project | What it does | Status |
| --- | --- | --- |
| [RAG Reliability Lab](rag-reliability/README.md) | Answers questions from documents with citations, refuses unsupported answers, and measures how often it succeeds | Working baseline |
| [Astrology RAG](astrology-rag/README.md) | My first RAG experiment: questions answered from a PDF by a local language model | Prototype |

## RAG Reliability Lab

A document question answering service with TF-IDF or dense retrieval, cited answers, a command line, a FastAPI endpoint, tests and CI. It runs locally and needs no paid API.

Results on 12 reworded questions and 2 unsupported ones, using a small synthetic document set:

| Method | Right document in top 3 | Correct answer and citation | Unsupported questions refused |
| --- | ---: | ---: | ---: |
| TF-IDF + extracted sentence | 12/12 | 5/12 | 0/2 |
| Dense retrieval + extracted sentence | 12/12 | 6/12 | 0/2 |
| TF-IDF + Qwen 2.5 Coder 7B | 12/12 | 8/12 | 2/2 |

**Main finding:** retrieval found the right document every time, but the final answer was still often wrong. Finding the right document is not enough, so answers need their own evaluation.

The test set is too small to support general claims. The [project README](rag-reliability/README.md) explains the metrics and limits.

### Try it

Requires Python 3.11 or newer.

```bash
git clone https://github.com/kinchev/ML-Portfolio.git
cd ML-Portfolio/rag-reliability
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'

rag-lab ask 'How long does an export link remain valid?'
rag-lab eval --evals evals/paraphrases.jsonl
python -m pytest -q
```

## Tools

Python, scikit-learn, Sentence Transformers, LangChain, ChromaDB, Ollama, FastAPI, pytest, Docker, GitHub Actions
