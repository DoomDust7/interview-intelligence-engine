from fastapi import APIRouter
from pydantic import BaseModel, Field

from app import vector_store

router = APIRouter(tags=["search"])


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(default=5, ge=1, le=20)


class ChunkResult(BaseModel):
    chunk_id: str
    transcript_id: str
    transcript_title: str
    timestamp: str
    text: str
    participant_role: str
    company_size: str
    tags: list[str]
    score: float


class SearchResponse(BaseModel):
    query: str
    results: list[ChunkResult]
    voyage_enabled: bool


@router.post("/search", response_model=SearchResponse)
async def search(req: SearchRequest):
    from app.embeddings import VOYAGE_ENABLED
    results = vector_store.search(req.query, top_k=req.top_k)
    return SearchResponse(
        query=req.query,
        voyage_enabled=VOYAGE_ENABLED,
        results=[
            ChunkResult(
                chunk_id=r.chunk.chunk_id,
                transcript_id=r.chunk.transcript_id,
                transcript_title=r.chunk.transcript_title,
                timestamp=r.chunk.timestamp,
                text=r.chunk.text,
                participant_role=r.chunk.participant_role,
                company_size=r.chunk.company_size,
                tags=r.chunk.tags,
                score=r.score,
            )
            for r in results
        ],
    )
