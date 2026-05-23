"""
Pre-compute the vector index and save to app/data/index.pkl.
Run once after cloning: python build_index.py

With VOYAGE_API_KEY set: uses voyage-3-lite embeddings (best quality).
Without it: falls back to TF-IDF (functional, zero additional API calls).
The resulting index.pkl is committed so the app starts instantly in prod.
"""
import asyncio
import os
import sys

# Allow running without a real Anthropic key during index build
os.environ.setdefault("ANTHROPIC_API_KEY", "__build_placeholder__")

sys.path.insert(0, ".")

from app import vector_store
from app.embeddings import VOYAGE_ENABLED

async def main():
    mode = "Voyage AI (voyage-3-lite)" if VOYAGE_ENABLED else "TF-IDF (set VOYAGE_API_KEY for semantic embeddings)"
    print(f"Embedding mode: {mode}")
    await vector_store.initialize()
    print(f"Done. Index saved to app/data/index.pkl ({vector_store.size()} chunks)")

asyncio.run(main())
