# Local PDF RAG (Ollama + CLI)

This project provides a simple local RAG CLI that reads PDFs from `knowledge/`, indexes them into a persistent Chroma vector store, and lets you chat against that indexed content.

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/) installed and running locally

Pull recommended models:

```bash
ollama pull llama3.1
ollama pull nomic-embed-text
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Optional config:

```bash
copy .env.example .env
```

## Use

1) Put PDFs in `knowledge/` (already includes `AD30_workshop_manual.pdf`).

2) Build/update vector index:

```bash
python rag_app.py ingest
```

Rebuild from scratch:

```bash
python rag_app.py ingest --rebuild
```

3) Start chat:

```bash
python rag_app.py chat
```

Type `exit` or `quit` to stop.

## Notes

- Vector index persists in `.chroma_db/`.
- Retrieval fetches extra vector hits, then reranks by keyword overlap with your question so queries like “diagnose engine problems” are less likely to return only raw fault-code tables.
- If you change chunking or embedding settings, rebuild the index: `python rag_app.py ingest --rebuild`.
- Answers are grounded in retrieved context and include source citations.
- If Ollama is not running, start it and retry.
