from pydantic import BaseModel, Field

class DocumentIn(BaseModel):
    document_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    metadata: dict = Field(default_factory=dict)

class DocumentOut(BaseModel):
    document_id: str
    chunks: int

class SearchIn(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)

class HitOut(BaseModel):
    document_id: str
    chunk_index: int
    text: str
    score: float
    metadata: dict
