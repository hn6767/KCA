"""Kolmogorov complexity approximation."""

import gzip

from ..models import Statement


def kolmogorov_gzip(text: str) -> float:
    """Approximate Kolmogorov complexity via gzip compression ratio."""
    text_bytes = text.encode("utf-8")
    compressed = gzip.compress(text_bytes, compresslevel=9)
    return len(compressed)


def kolmogorov_concepts(statement: Statement) -> int:
    """Concept-count complexity. Requires premise extraction to have run."""
    return len(statement.concepts) if statement.concepts else 0
