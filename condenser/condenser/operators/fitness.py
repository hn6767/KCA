"""Combined fitness function."""

from ..models import Statement


def compute_fitness(statement: Statement) -> float:
    """
    Fitness = Scope / Complexity
    Scope = (Breadth * Specificity) / Premise_Cost

    Guards:
    - If premise_cost == 0: statement is a tautology, fitness = 0
    - If breadth == 0: statement applies nowhere, fitness = 0
    - If complexity == 0: shouldn't happen with gzip, but guard anyway
    """
    if (
        not statement.premise_cost
        or not statement.breadth
        or not statement.complexity_gzip
    ):
        statement.scope = 0.0
        statement.fitness = 0.0
        return 0.0

    scope = (statement.breadth * statement.specificity) / statement.premise_cost
    fitness = scope / statement.complexity_gzip

    statement.scope = scope
    statement.fitness = fitness
    return fitness
