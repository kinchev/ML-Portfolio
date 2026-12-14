# Astrology RAG

My first retrieval-augmented generation (RAG) experiment. It answers a question from a PDF using a language model that runs on my own computer.

## How it works

1. Load `astrology.pdf` and split it into 1,000-character chunks with a 200-character overlap.
2. Turn each chunk into an embedding with `all-MiniLM-L6-v2`.
3. Store the embeddings in ChromaDB.
4. Retrieve the five chunks closest to the question.
5. Ask Qwen 2.5 Coder 7B, through Ollama, to answer from those chunks only, or say it does not know.

## Run it

You need Python, [Ollama](https://ollama.com) and your own PDF with a text layer. The PDF I used is not included.

```bash
cd astrology-rag
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
ollama pull qwen2.5-coder:7b
# Save your PDF here as astrology.pdf
python main.py
```

To ask something else, change `query` in `main.py`.

## Known limits

- The question is written in the code; there is no user interface.
- Answer quality has not been measured.
- Each run adds the chunks to `chroma_db` again. Delete that folder before a new run to avoid duplicates.

I built [RAG Reliability Lab](../rag-reliability/README.md) next to add evaluation, citations and tests.
