"""Merge operator for combining two knowledge statements."""

import logging

from ..config import CondenserConfig
from ..llm import LLMClient
from ..models import MergeResult, Statement
from .scope import extract_premises

logger = logging.getLogger(__name__)

MERGE_SYSTEM_PROMPT = """\
You are a knowledge theorist. You will be given two knowledge statements.
Your job is to produce a SINGLE more general statement that subsumes both.

Constraints:
1. SUBSUMPTION: Everything explainable by either input must be explainable by your output.
2. COMPRESSION: Your output must use FEWER independent concepts than the union of both inputs' concepts.
3. NON-VACUITY: Your output must remain falsifiable. It must make specific claims, not vague gestures.

If you CANNOT produce a statement satisfying all three constraints, respond with:
{"merged": false, "reason": "<why these resist unification>"}

If you CAN, respond with:
{"merged": true, "statement": "<the merged statement>", "reasoning": "<brief explanation of how it subsumes both>"}

Respond with ONLY the JSON object. No markdown, no preamble."""


def _attempt_merge(
    s_a: Statement,
    s_b: Statement,
    llm: LLMClient,
    config: CondenserConfig,
) -> MergeResult:
    """Single merge attempt between two statements."""
    user_prompt = f"Statement A: {s_a.text}\n\nStatement B: {s_b.text}"

    try:
        result = llm.complete_json(
            system=MERGE_SYSTEM_PROMPT,
            user=user_prompt,
            temperature=config.merge_temperature,
        )
    except Exception as e:
        logger.error("Merge LLM call failed: %s", e)
        return MergeResult(
            parent_a=s_a.id,
            parent_b=s_b.id,
            merge_failed=True,
            failure_reason=f"LLM call failed: {e}",
        )

    if not result.get("merged"):
        return MergeResult(
            parent_a=s_a.id,
            parent_b=s_b.id,
            merge_failed=True,
            failure_reason=result.get("reason", "Merge rejected by LLM"),
        )

    merged_text = result.get("statement", "")
    if not merged_text:
        return MergeResult(
            parent_a=s_a.id,
            parent_b=s_b.id,
            merge_failed=True,
            failure_reason="Empty merged statement",
        )

    child = Statement(
        id="",  # Will be assigned by tournament
        text=merged_text,
        generation=-1,  # Will be assigned by tournament
        parent_ids=[s_a.id, s_b.id],
    )

    # Post-merge validation: check compression constraint
    extract_premises(child, llm, config)

    parent_concepts = set()
    if s_a.concepts:
        parent_concepts.update(s_a.concepts)
    if s_b.concepts:
        parent_concepts.update(s_b.concepts)

    if child.concepts and len(child.concepts) >= len(parent_concepts):
        return MergeResult(
            parent_a=s_a.id,
            parent_b=s_b.id,
            merge_failed=True,
            failure_reason="compression constraint violated",
        )

    return MergeResult(
        parent_a=s_a.id,
        parent_b=s_b.id,
        child=child,
        merge_failed=False,
    )


def merge(
    s_a: Statement,
    s_b: Statement,
    llm: LLMClient,
    config: CondenserConfig,
) -> MergeResult:
    """Merge two statements. If merge_samples > 1, try multiple times and keep the best."""
    if config.merge_samples <= 1:
        return _attempt_merge(s_a, s_b, llm, config)

    # Multiple samples: try N times and keep the best (by fitness after scoring)
    best_result = None
    for _ in range(config.merge_samples):
        result = _attempt_merge(s_a, s_b, llm, config)
        if not result.merge_failed:
            if best_result is None or best_result.merge_failed:
                best_result = result
            elif (
                result.child
                and best_result.child
                and (result.child.premise_cost or 999)
                < (best_result.child.premise_cost or 999)
            ):
                best_result = result
        elif best_result is None:
            best_result = result

    return best_result
