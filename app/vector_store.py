"""
Vector store: turn-level chunking, numpy cosine search, pickle persistence.

Turn-level chunking rationale: participant turns are natural semantic units in
interview transcripts. Sliding-window chunking would split quotes mid-sentence
and mix context from different topics.
"""
import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.embeddings import embed, embed_query

INDEX_PATH = Path(__file__).parent / "data" / "index.pkl"
TRANSCRIPTS_PATH = Path(__file__).parent / "data" / "transcripts.json"


@dataclass
class Chunk:
    chunk_id: str
    transcript_id: str
    transcript_title: str
    speaker: str
    timestamp: str
    text: str
    participant_role: str
    company_size: str
    tags: list[str] = field(default_factory=list)
    embedding: list[float] = field(default_factory=list)


@dataclass
class SearchResult:
    chunk: Chunk
    score: float


# ---------------------------------------------------------------------------
# Module state
# ---------------------------------------------------------------------------

_chunks: list[Chunk] = []
_matrix: np.ndarray | None = None  # shape (n, EMBED_DIM), float32, pre-normalized


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def initialize() -> None:
    """Load index from disk or build from transcripts.json and save."""
    global _chunks, _matrix
    if INDEX_PATH.exists():
        with open(INDEX_PATH, "rb") as f:
            saved = pickle.load(f)
        _chunks = saved["chunks"]
        _matrix = np.array([c.embedding for c in _chunks], dtype=np.float32)
        print(f"[vector_store] Loaded {len(_chunks)} chunks from index")
    else:
        print("[vector_store] Building index from transcripts...")
        _chunks = _extract_chunks()
        texts = [c.text for c in _chunks]
        embeddings = embed(texts)
        for chunk, emb in zip(_chunks, embeddings):
            chunk.embedding = emb
        _matrix = np.array(embeddings, dtype=np.float32)
        save_index()
        print(f"[vector_store] Built and saved {len(_chunks)} chunks")


def save_index() -> None:
    with open(INDEX_PATH, "wb") as f:
        pickle.dump({"chunks": _chunks}, f)


def add_chunks(new_chunks: list[Chunk]) -> None:
    """Add new chunks to the live in-memory index (used by upload endpoint)."""
    global _chunks, _matrix
    texts = [c.text for c in new_chunks]
    embeddings = embed(texts)
    for chunk, emb in zip(new_chunks, embeddings):
        chunk.embedding = emb
    _chunks.extend(new_chunks)
    new_rows = np.array(embeddings, dtype=np.float32)
    _matrix = new_rows if _matrix is None else np.vstack([_matrix, new_rows])
    save_index()


def search(query: str, top_k: int = 5) -> list[SearchResult]:
    if _matrix is None or len(_chunks) == 0:
        return []
    q_emb = np.array(embed_query(query), dtype=np.float32)
    scores = _matrix @ q_emb  # vectorized cosine similarity (vectors are normalized)
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [SearchResult(chunk=_chunks[i], score=float(scores[i])) for i in top_indices]


def get_chunks_by_ids(chunk_ids: list[str]) -> list[SearchResult]:
    id_set = set(chunk_ids)
    return [SearchResult(chunk=c, score=1.0) for c in _chunks if c.chunk_id in id_set]


def size() -> int:
    return len(_chunks)


def all_transcripts_meta() -> list[dict]:
    """Return deduplicated transcript metadata (no turns)."""
    seen: set[str] = set()
    result = []
    with open(TRANSCRIPTS_PATH) as f:
        transcripts = json.load(f)
    for t in transcripts:
        if t["id"] not in seen:
            seen.add(t["id"])
            result.append({
                "id": t["id"],
                "title": t["title"],
                "participant": t["participant"],
                "conducted_by": t["conducted_by"],
                "date": t["date"],
                "duration_minutes": t["duration_minutes"],
                "tags": t["tags"],
                "turn_count": sum(1 for turn in t["turns"] if turn["speaker"] == "participant"),
            })
    return result


def get_transcript_by_id(transcript_id: str) -> dict | None:
    with open(TRANSCRIPTS_PATH) as f:
        transcripts = json.load(f)
    for t in transcripts:
        if t["id"] == transcript_id:
            return t
    return None


# ---------------------------------------------------------------------------
# Internal: chunk extraction
# ---------------------------------------------------------------------------

def _extract_chunks() -> list[Chunk]:
    with open(TRANSCRIPTS_PATH) as f:
        transcripts = json.load(f)
    chunks: list[Chunk] = []
    for transcript in transcripts:
        participant = transcript["participant"]
        turn_idx = 0
        for turn in transcript["turns"]:
            if turn["speaker"] != "participant":
                continue
            turn_idx += 1
            chunks.append(Chunk(
                chunk_id=f"{transcript['id']}_turn_{turn_idx:02d}",
                transcript_id=transcript["id"],
                transcript_title=transcript["title"],
                speaker="participant",
                timestamp=turn["timestamp"],
                text=turn["text"],
                participant_role=participant["role"],
                company_size=participant["company_size"],
                tags=transcript["tags"],
            ))
    return chunks


def chunks_from_raw_text(transcript_id: str, title: str, role: str,
                          company_size: str, text: str) -> list[Chunk]:
    """Split a raw pasted transcript into paragraph-level chunks."""
    paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 50]
    chunks = []
    for idx, para in enumerate(paragraphs, start=1):
        chunks.append(Chunk(
            chunk_id=f"{transcript_id}_p_{idx:02d}",
            transcript_id=transcript_id,
            transcript_title=title,
            speaker="participant",
            timestamp="",
            text=para,
            participant_role=role,
            company_size=company_size,
            tags=["uploaded"],
        ))
    return chunks
