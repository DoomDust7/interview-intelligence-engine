"""
Embedding module with two paths:
- Voyage AI (voyage-3-lite, 512-dim) when VOYAGE_API_KEY is set — best retrieval quality
- TF-IDF sparse vectors projected to 512-dim when no key is present — useful fallback

The dual-path design means the app works with a single Anthropic key while rewarding
users who add a Voyage key with meaningfully better semantic search.
"""
import hashlib
import math
from collections import defaultdict

import numpy as np

from app.config import settings

VOYAGE_ENABLED = bool(settings.voyage_api_key)
EMBED_DIM = 512

if VOYAGE_ENABLED:
    import voyageai
    _voyage = voyageai.Client(api_key=settings.voyage_api_key)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def embed(texts: list[str]) -> list[list[float]]:
    """Embed a batch of document texts. Returns normalized float vectors."""
    if VOYAGE_ENABLED:
        return _voyage_embed(texts, input_type="document")
    return _tfidf_embed(texts)


def embed_query(text: str) -> list[float]:
    """Embed a single query string. Returns a normalized float vector."""
    if VOYAGE_ENABLED:
        return _voyage_embed([text], input_type="query")[0]
    return _tfidf_embed([text])[0]


# ---------------------------------------------------------------------------
# Voyage AI path
# ---------------------------------------------------------------------------

def _voyage_embed(texts: list[str], input_type: str) -> list[list[float]]:
    result = _voyage.embed(texts, model="voyage-3-lite", input_type=input_type)
    return [_normalize(v) for v in result.embeddings]


# ---------------------------------------------------------------------------
# TF-IDF fallback path
# ---------------------------------------------------------------------------

# Module-level corpus state — built lazily from the first batch of documents
_corpus_vocab: dict[str, int] = {}
_idf: dict[str, float] = {}
_corpus_docs: list[list[str]] = []


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


def _build_corpus(doc_batches: list[list[str]]) -> None:
    global _corpus_vocab, _idf, _corpus_docs
    all_docs = [_tokenize(t) for t in doc_batches]
    _corpus_docs = all_docs

    df: dict[str, int] = defaultdict(int)
    for doc in all_docs:
        for term in set(doc):
            df[term] += 1

    n = len(all_docs)
    _idf = {term: math.log((n + 1) / (count + 1)) + 1 for term, count in df.items()}
    _corpus_vocab = {term: i for i, term in enumerate(sorted(_idf.keys()))}


def _tfidf_vector(tokens: list[str]) -> np.ndarray:
    tf: dict[str, float] = defaultdict(float)
    for t in tokens:
        tf[t] += 1.0
    length = len(tokens) or 1
    for t in tf:
        tf[t] /= length

    # Sparse TF-IDF → hash-projected to EMBED_DIM to keep memory bounded
    vec = np.zeros(EMBED_DIM, dtype=np.float32)
    for term, tf_val in tf.items():
        idf_val = _idf.get(term, 1.0)
        score = tf_val * idf_val
        # Deterministic hash projection: each term → one bucket in [0, EMBED_DIM)
        bucket = int(hashlib.md5(term.encode()).hexdigest(), 16) % EMBED_DIM
        vec[bucket] += score
    return vec


def _tfidf_embed(texts: list[str]) -> list[list[float]]:
    if not _idf:
        _build_corpus(texts)
    result = []
    for text in texts:
        tokens = _tokenize(text)
        vec = _tfidf_vector(tokens)
        result.append(_normalize(vec.tolist()))
    return result


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _normalize(v: list[float]) -> list[float]:
    arr = np.array(v, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-9:
        return arr.tolist()
    return (arr / norm).tolist()
