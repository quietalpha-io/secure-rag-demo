"""Answer synthesis: extractive fallback and optional LLM generation."""
from __future__ import annotations

import logging
import os
from typing import List, Optional, Tuple

from app.models import AccessLevel, DocumentChunk
from app.pii import redact_pii

logger = logging.getLogger(__name__)

ABSTENTION_THRESHOLD = float(os.getenv("ABSTENTION_THRESHOLD", "0.25"))

ABSTENTION_MESSAGE = (
    "I was unable to find relevant information in the documents you are authorised "
    "to access. This may mean the topic is not covered in the available corpus, or "
    "the content exists at a classification level above your current access. "
    "Please contact your administrator if you believe this is incorrect."
)


def _build_extractive_answer(
    query: str,
    results: List[Tuple[DocumentChunk, float]],
) -> str:
    """Build an extractive answer by concatenating the most relevant chunk excerpts."""
    parts = [f'Based on the available documents, here is what was found for: "{query}"\n']
    for chunk, score in results:
        parts.append(
            f"\n--- Source: {chunk.doc_title} (Chunk {chunk.chunk_index}, "
            f"confidence: {score:.3f}) ---\n{chunk.content}\n"
        )
    return "".join(parts)


def _build_llm_answer(
    query: str,
    results: List[Tuple[DocumentChunk, float]],
    user_access_level: AccessLevel,
) -> Optional[str]:
    """Call OpenAI gpt-4o-mini to synthesise an answer from retrieved chunks.

    Returns None if OPENAI_API_KEY is not set or the call fails.
    """
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None

    try:
        from openai import OpenAI  # type: ignore

        client = OpenAI(api_key=api_key)

        context_parts: List[str] = []
        for chunk, score in results:
            context_parts.append(
                f"[Source: {chunk.doc_title}, Chunk {chunk.chunk_index}, "
                f"confidence={score:.3f}]\n{chunk.content}"
            )
        context_text = "\n\n".join(context_parts)

        system_prompt = (
            "You are a secure enterprise knowledge assistant. "
            "Answer ONLY using the provided context. "
            "Never fabricate information. "
            "Always cite sources by title and chunk index. "
            "If the context does not contain enough information to answer, say so explicitly. "
            f"The user has access level: {user_access_level.value}."
        )

        user_prompt = (
            f"Context:\n{context_text}\n\n"
            f"Question: {query}\n\n"
            "Provide a clear, accurate answer citing your sources."
        )

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=1024,
            temperature=0.1,
        )
        return response.choices[0].message.content
    except Exception as exc:
        logger.warning("LLM call failed, falling back to extractive answer: %s", exc)
        return None


def generate(
    query: str,
    results: List[Tuple[DocumentChunk, float]],
    user_access_level: AccessLevel,
) -> Tuple[str, bool, Optional[str], bool]:
    """Generate an answer from retrieved chunks.

    Returns:
        (answer, abstained, abstention_reason, pii_redacted)

    Abstention occurs when:
        - No results were retrieved.
        - The best score is below ABSTENTION_THRESHOLD.

    PII in the answer is always redacted before returning.
    """
    # Case 1: no results at all
    if not results:
        return ABSTENTION_MESSAGE, True, "No relevant documents found.", False

    # Case 2: best score below threshold
    best_score = results[0][1]
    if best_score < ABSTENTION_THRESHOLD:
        reason = (
            f"Best confidence {best_score:.3f} is below the abstention threshold "
            f"{ABSTENTION_THRESHOLD}. No sufficiently relevant content found."
        )
        return ABSTENTION_MESSAGE, True, reason, False

    # Generate answer — try LLM first, fall back to extractive
    answer = _build_llm_answer(query, results, user_access_level)
    if answer is None:
        answer = _build_extractive_answer(query, results)

    # PII redaction
    redacted_answer, pii_found, findings = redact_pii(answer)
    if pii_found:
        logger.warning(
            "PII detected and redacted in generated answer: %s finding(s) — types: %s",
            len(findings),
            [f.pii_type for f in findings],
        )

    return redacted_answer, False, None, pii_found
