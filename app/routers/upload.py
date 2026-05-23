import uuid

from fastapi import APIRouter, Form, HTTPException
from pydantic import BaseModel

from app import vector_store

router = APIRouter(tags=["upload"])


class UploadResponse(BaseModel):
    transcript_id: str
    chunks_added: int


@router.post("/upload", response_model=UploadResponse)
async def upload_transcript(
    title: str = Form(...),
    role: str = Form(default="Unknown Role"),
    company_size: str = Form(default="Unknown"),
    text: str = Form(...),
):
    if len(text.strip()) < 100:
        raise HTTPException(status_code=400, detail="Transcript text too short (min 100 chars)")

    transcript_id = f"upload_{uuid.uuid4().hex[:8]}"
    chunks = vector_store.chunks_from_raw_text(
        transcript_id=transcript_id,
        title=title,
        role=role,
        company_size=company_size,
        text=text,
    )
    if not chunks:
        raise HTTPException(status_code=400, detail="No usable paragraphs found in transcript")

    vector_store.add_chunks(chunks)
    return UploadResponse(transcript_id=transcript_id, chunks_added=len(chunks))
