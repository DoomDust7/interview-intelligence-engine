"""
Retrieval eval: precision@k over a labeled query set.

Run: python evals/eval_search.py

Demonstrates the quality gap between TF-IDF and Voyage AI embeddings,
and provides a repeatable baseline for measuring retrieval improvements —
directly relevant to GQ's "evals and quality measures" challenge.
"""
import asyncio
import os
import sys

# Allow running without a real Anthropic key
os.environ.setdefault("ANTHROPIC_API_KEY", "__eval_placeholder__")
sys.path.insert(0, ".")

from app import vector_store

# ---------------------------------------------------------------------------
# Labeled test set: (query, set of chunk_ids that are relevant)
# ---------------------------------------------------------------------------
LABELED_QUERIES = [
    (
        "problems during onboarding and setup",
        {"t001_turn_01", "t001_turn_02", "t001_turn_13"},
    ),
    (
        "how did you justify the ROI and cost to leadership",
        {"t002_turn_02", "t002_turn_06"},
    ),
    (
        "data privacy GDPR and security compliance concerns",
        {"t003_turn_01", "t003_turn_02", "t003_turn_03", "t003_turn_04"},
    ),
    (
        "using the API or building custom integrations",
        {"t004_turn_01", "t004_turn_02", "t004_turn_03"},
    ),
    (
        "switching from Dovetail and migration pain",
        {"t005_turn_01", "t005_turn_03", "t005_turn_04"},
    ),
    (
        "missing features or things you want added",
        {"t001_turn_09", "t004_turn_06", "t005_turn_05"},
    ),
    (
        "participant panel quality and recruiting reliability",
        {"t002_turn_04", "t004_turn_05"},
    ),
    (
        "time savings and productivity improvements",
        {"t001_turn_10", "t002_turn_02", "t005_turn_05"},
    ),
]


def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    hits = sum(1 for rid in retrieved_ids[:k] if rid in relevant_ids)
    return hits / k


async def run_evals(top_k: int = 5):
    await vector_store.initialize()

    from app.embeddings import VOYAGE_ENABLED
    mode = "Voyage AI" if VOYAGE_ENABLED else "TF-IDF (set VOYAGE_API_KEY for semantic mode)"
    print(f"\nRetrieval Eval — {mode}")
    print("=" * 70)
    print(f"{'Query':<45}  {'P@1':>5}  {'P@3':>5}  {'P@5':>5}")
    print("-" * 70)

    p1_total, p3_total, p5_total = 0.0, 0.0, 0.0
    for query, relevant in LABELED_QUERIES:
        results = vector_store.search(query, top_k=top_k)
        retrieved_ids = [r.chunk.chunk_id for r in results]
        p1 = precision_at_k(retrieved_ids, relevant, 1)
        p3 = precision_at_k(retrieved_ids, relevant, 3)
        p5 = precision_at_k(retrieved_ids, relevant, 5)
        p1_total += p1
        p3_total += p3
        p5_total += p5
        q_short = query[:43] + ".." if len(query) > 43 else query
        print(f"  {q_short:<45}  {p1:>5.2f}  {p3:>5.2f}  {p5:>5.2f}")

    n = len(LABELED_QUERIES)
    print("-" * 70)
    print(f"  {'Mean Average Precision':<45}  {p1_total/n:>5.2f}  {p3_total/n:>5.2f}  {p5_total/n:>5.2f}")
    print()
    if not VOYAGE_ENABLED:
        print("Tip: set VOYAGE_API_KEY to compare against Voyage AI embeddings.")


asyncio.run(run_evals())
