"""
Claude integration: structured excerpt formatting + streaming synthesis.

Design decisions:
- Claude receives a structured excerpt block, NOT raw transcript dumps.
  Context quality drives output quality; curated inputs outperform long paste-ins.
- Streaming via SSE: long synthesis responses feel stuck without it.
- Explicit grounding rules in system prompt prevent hallucination.
- Structured Pydantic output is used for machine-to-machine search results;
  prose streaming is used for human-facing synthesis. Right tool for each job.
"""
from typing import AsyncGenerator

import anthropic

from app.config import settings
from app.vector_store import SearchResult

_client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)

_SYSTEM_PROMPT = """You are a senior UX researcher analyzing customer interview excerpts for a B2B SaaS product team.

Your job is to synthesize retrieved interview excerpts into actionable product intelligence.

Rules:
- Ground every claim in a specific quote from the provided excerpts. Do not invent.
- Use participant role and company size to contextualize findings (e.g., enterprise vs. mid-market signals different urgency).
- Structure output with these exact headers: ## Key Themes, ## Pain Points, ## Notable Quotes, ## Recommended Follow-up Questions
- Notable Quotes must be verbatim from the source text, attributed as (*Role*, *Company Size*).
- Recommended Follow-up Questions must be specific to the evidence, not generic research questions.
- If the excerpts do not contain sufficient evidence to answer the research question, say so explicitly rather than speculating."""

_USER_TEMPLATE = """Research question: {query}

Retrieved interview excerpts (ranked by relevance):

{excerpts_block}

Synthesize the above into a structured research brief. Be specific and quote directly from the excerpts."""


def _format_excerpts(results: list[SearchResult]) -> str:
    lines = []
    for i, r in enumerate(results, start=1):
        c = r.chunk
        score_display = f"{r.score:.2f}" if r.score < 1.0 else "selected"
        lines.append(
            f"[Excerpt {i} — Relevance: {score_display}]\n"
            f"Speaker: {c.participant_role} | {c.company_size}\n"
            f'Source: "{c.transcript_title}"\n'
            f"Quote: {c.text}\n"
        )
    return "\n".join(lines)


async def stream_insights(query: str, results: list[SearchResult]) -> AsyncGenerator[str, None]:
    """Yield Claude's synthesis token by token as an async generator."""
    excerpts_block = _format_excerpts(results)
    user_message = _USER_TEMPLATE.format(query=query, excerpts_block=excerpts_block)

    async with _client.messages.stream(
        model="claude-sonnet-4-6",
        max_tokens=1500,
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    ) as stream:
        async for text in stream.text_stream:
            yield text
