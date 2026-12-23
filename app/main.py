"""FastAPI retrieval service: ingest documents, search chunks by relevance.

Run: uvicorn app.main:app --reload
"""
from fastapi import FastAPI, HTTPException
from .models import DocumentIn, DocumentOut, HitOut, SearchIn
from .store import VectorStore

app = FastAPI(title="RAG Retrieval Service", version="0.1.0")
store = VectorStore()

@app.get("/health")
def health() -> dict:
    return {"status": "ok", "documents": len(store.document_ids()), "chunks": len(store.chunks)}

@app.post("/documents", response_model=DocumentOut, status_code=201)
def add_document(doc: DocumentIn) -> DocumentOut:
    try:
        n = store.add_document(doc.document_id, doc.text, doc.metadata)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    return DocumentOut(document_id=doc.document_id, chunks=n)

@app.get("/documents")
def list_documents() -> dict:
    return {"document_ids": store.document_ids()}

@app.post("/search", response_model=list[HitOut])
def search(req: SearchIn) -> list[HitOut]:
    hits = store.search(req.query, req.top_k, req.min_score)
    return [HitOut(**h.__dict__) for h in hits]
