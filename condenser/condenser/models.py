"""Core data structures for the Knowledge Condensation Engine."""

from pydantic import BaseModel


class Statement(BaseModel):
    id: str
    text: str
    generation: int
    parent_ids: list[str] = []
    concepts: list[str] | None = None
    breadth_hits: dict[str, str] | None = None
    specificity_scores: dict[str, int] | None = None
    breadth: float | None = None
    specificity: float | None = None
    premise_cost: int | None = None
    complexity_gzip: float | None = None
    complexity_concepts: int | None = None
    scope: float | None = None
    fitness: float | None = None


class MergeResult(BaseModel):
    parent_a: str
    parent_b: str
    child: Statement | None = None
    merge_failed: bool = False
    failure_reason: str | None = None


class Generation(BaseModel):
    number: int
    statements: list[Statement]
    merges_attempted: int = 0
    merges_succeeded: int = 0
    merges_failed: int = 0
    top_fitness: float | None = None
    mean_fitness: float | None = None


class RunResult(BaseModel):
    config: dict
    generations: list[Generation]
    condensate: Statement
    merge_graph_edges: list[tuple[str, str, bool]]
    concept_survival: dict[str, list[int]]
    scope_trajectory: list[tuple[int, float]]
    fitness_trajectory: list[tuple[int, float]]
