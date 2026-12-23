from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_and_search_flow():
    assert client.get("/health").status_code == 200
    r = client.post("/documents", json={"document_id": "d1", "text": "Databricks Delta Lake supports ACID transactions on data lakes."})
    assert r.status_code == 201 and r.json()["chunks"] >= 1
    r = client.post("/search", json={"query": "Delta Lake ACID", "top_k": 3})
    assert r.status_code == 200
    assert r.json()[0]["document_id"] == "d1"

def test_validation_error():
    assert client.post("/search", json={"query": ""}).status_code == 422
