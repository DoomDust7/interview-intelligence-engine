from fastapi import APIRouter, HTTPException

from app import vector_store

router = APIRouter(prefix="/transcripts", tags=["transcripts"])


@router.get("")
async def list_transcripts():
    return vector_store.all_transcripts_meta()


@router.get("/{transcript_id}")
async def get_transcript(transcript_id: str):
    transcript = vector_store.get_transcript_by_id(transcript_id)
    if transcript is None:
        raise HTTPException(status_code=404, detail="Transcript not found")
    return transcript
