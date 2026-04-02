"""Semantic deduplication of statements using LLM similarity scoring."""

import logging

from .llm import LLMClient
from .models import Statement
from .operators.complexity import kolmogorov_gzip

logger = logging.getLogger(__name__)

DEDUP_SYSTEM_PROMPT = """\
You are comparing knowledge statements for semantic equivalence.
Two statements are equivalent if they make the same core claim, even if worded differently.
Rate their similarity from 0.0 (completely different) to 1.0 (same claim, different words).

Respond with ONLY: {"similarity": <float>}"""


def deduplicate(
    statements: list[Statement],
    llm: LLMClient,
    threshold: float,
) -> list[Statement]:
    """Remove semantically duplicate statements within a generation.

    For each duplicate pair, keep the one with lower gzip complexity (shorter).
    Only compares within the provided list (same generation).
    """
    if len(statements) <= 1:
        return statements

    to_remove: set[str] = set()

    for i in range(len(statements)):
        if statements[i].id in to_remove:
            continue
        for j in range(i + 1, len(statements)):
            if statements[j].id in to_remove:
                continue

            user_prompt = (
                f"Statement A: {statements[i].text}\n\n"
                f"Statement B: {statements[j].text}"
            )

            try:
                result = llm.complete_json(
                    system=DEDUP_SYSTEM_PROMPT,
                    user=user_prompt,
                    temperature=0.1,
                )
                similarity = float(result.get("similarity", 0.0))
            except Exception:
                logger.warning(
                    "Dedup comparison failed for %s vs %s",
                    statements[i].id,
                    statements[j].id,
                )
                continue

            if similarity >= threshold:
                # Keep the one with lower gzip complexity
                gz_i = kolmogorov_gzip(statements[i].text)
                gz_j = kolmogorov_gzip(statements[j].text)
                discard = statements[j].id if gz_i <= gz_j else statements[i].id
                to_remove.add(discard)
                logger.info(
                    "Dedup: removing %s (similarity %.2f with %s)",
                    discard,
                    similarity,
                    statements[i].id if discard == statements[j].id else statements[j].id,
                )

    return [s for s in statements if s.id not in to_remove]
