# RAG Retrieval Service

A small, working retrieval service for Retrieval-Augmented Generation (RAG):
ingest documents, chunk them, embed the chunks, and search by relevance.
Built by Tejaswini Chinthala as a portfolio project.

## What it does
- **Chunking** (`app/chunking.py`) — size/overlap chunking that prefers sentence boundaries.
- **Embeddings** (`app/embeddings.py`) — an `Embedder` interface with a local,
  dependency-free **TF-IDF fallback**, so it runs with no API key. A hosted
  embedding model can be dropped in behind the same interface.
- **Vector search** (`app/store.py`) — in-memory cosine-similarity search over chunks,
  with document replacement on re-ingest.
- **API** (`app/main.py`) — FastAPI endpoints below.

## Honest scope
This is a portfolio/demo service: storage is in-memory (data is lost on restart)
and TF-IDF is a lexical baseline, not a semantic embedding model. The interfaces
are shaped so a real vector database and embedding provider can replace them.

## Run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

```bash
curl -X POST localhost:8000/documents -H 'content-type: application/json' \
  -d '{"document_id":"d1","text":"Kafka partitions provide parallelism and ordering."}'
curl -X POST localhost:8000/search -H 'content-type: application/json' \
  -d '{"query":"kafka parallelism","top_k":3}'
```

## Tests
```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

## License
MIT — see [LICENSE](LICENSE).
