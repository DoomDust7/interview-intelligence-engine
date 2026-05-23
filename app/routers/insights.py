from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app import claude_client, vector_store

router = APIRouter(tags=["insights"])


class InsightsRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    chunk_ids: list[str] = Field(..., min_length=1, max_length=20)


@router.post("/insights")
async def generate_insights(req: InsightsRequest):
    results = vector_store.get_chunks_by_ids(req.chunk_ids)
    if not results:
        async def empty():
            yield "data: No matching chunks found.\n\n"
        return StreamingResponse(empty(), media_type="text/event-stream")

    async def event_stream():
        async for token in claude_client.stream_insights(req.query, results):
            # SSE format: each message is "data: <payload>\n\n"
            escaped = token.replace("\n", "\\n")
            yield f"data: {escaped}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
