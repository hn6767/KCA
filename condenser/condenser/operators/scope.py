"""Scope calculator: breadth, specificity, and premise cost extraction."""

import logging
from statistics import mean

from ..config import CondenserConfig
from ..llm import LLMClient
from ..models import Statement

logger = logging.getLogger(__name__)

SCOPE_SYSTEM_PROMPT = """\
You are a scientific scope evaluator. You will be given a knowledge principle and a list of domains.

For EACH domain, determine:
1. Does this principle generate at least one FALSIFIABLE prediction in this domain? (yes/no)
2. If yes, state the prediction in one sentence.
3. Rate the prediction's specificity:
   - 1 = Existential ("something related exists or happens")
   - 2 = Directional ("X increases/decreases with Y")
   - 3 = Quantitative relationship ("X scales as Y^2")
   - 4 = Precise numerical ("X = specific value")

Respond with ONLY a JSON object. No markdown, no preamble.
Format:
{
  "evaluations": {
    "<domain_name>": {
      "applies": true/false,
      "prediction": "<the prediction or null>",
      "specificity": <1-4 or null>
    },
    ...
  }
}

Be STRICT. Only mark "applies": true if the principle genuinely generates a non-trivial, falsifiable prediction in that domain. Err on the side of "no" over making a stretch."""

PREMISE_SYSTEM_PROMPT = """\
You are a logical analyst. Given a knowledge statement, extract every INDEPENDENT concept or assumption it requires.

Rules:
- Two concepts are independent if neither is derivable from the other within the statement's own framework.
- Count fundamental primitives, not surface-level words. "Compression" and "encoding" might be one concept if one implies the other in context.
- Be precise. List each concept as a short phrase.

Respond with ONLY a JSON object:
{"concepts": ["concept1", "concept2", ...]}

No markdown, no preamble."""


def evaluate_scope(
    statement: Statement,
    taxonomy: list[str],
    llm: LLMClient,
    config: CondenserConfig,
) -> None:
    """Evaluate breadth and specificity of a statement across the taxonomy."""
    domains_text = "\n".join(taxonomy)
    user_prompt = f"Principle: {statement.text}\n\nDomains:\n{domains_text}"

    try:
        result = llm.complete_json(
            system=SCOPE_SYSTEM_PROMPT,
            user=user_prompt,
            temperature=config.eval_temperature,
            max_tokens=4000,
        )
    except Exception:
        logger.error("Scope evaluation failed for %s", statement.id)
        statement.breadth = 0.0
        statement.specificity = 0.0
        return

    evaluations = result.get("evaluations", {})

    breadth_hits = {}
    specificity_scores = {}

    for domain, eval_data in evaluations.items():
        if eval_data.get("applies"):
            prediction = eval_data.get("prediction", "")
            breadth_hits[domain] = prediction or ""
            spec = eval_data.get("specificity")
            if spec is not None:
                specificity_scores[domain] = int(spec)

    statement.breadth_hits = breadth_hits
    statement.specificity_scores = specificity_scores
    statement.breadth = float(len(breadth_hits))
    statement.specificity = (
        mean(specificity_scores.values()) if specificity_scores else 0.0
    )


def extract_premises(
    statement: Statement,
    llm: LLMClient,
    config: CondenserConfig,
) -> None:
    """Extract independent concepts/premises from a statement."""
    user_prompt = f"Statement: {statement.text}"

    try:
        result = llm.complete_json(
            system=PREMISE_SYSTEM_PROMPT,
            user=user_prompt,
            temperature=config.eval_temperature,
        )
    except Exception:
        logger.error("Premise extraction failed for %s", statement.id)
        statement.concepts = []
        statement.premise_cost = 0
        return

    concepts = result.get("concepts", [])
    statement.concepts = concepts
    statement.premise_cost = len(concepts)
