"""Main condensation tournament loop."""

import logging
from itertools import combinations
from statistics import mean

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from .config import CondenserConfig
from .dedup import deduplicate
from .diagnostics import compute_concept_survival
from .llm import LLMClient
from .models import Generation, RunResult, Statement
from .operators.complexity import kolmogorov_gzip
from .operators.fitness import compute_fitness
from .operators.merge import merge
from .operators.scope import evaluate_scope, extract_premises
from .taxonomy import load_taxonomy

logger = logging.getLogger(__name__)
console = Console()


def score_statement(
    s: Statement,
    taxonomy: list[str],
    llm: LLMClient,
    config: CondenserConfig,
) -> None:
    """Run all evaluators on a statement and populate its fields."""
    evaluate_scope(s, taxonomy, llm, config)
    extract_premises(s, llm, config)
    s.complexity_gzip = kolmogorov_gzip(s.text)
    s.complexity_concepts = len(s.concepts) if s.concepts else 0
    compute_fitness(s)


def run_condensation(
    g0_statements: list[Statement],
    config: CondenserConfig,
) -> RunResult:
    """Main tournament loop. Returns full run result with diagnostics."""
    llm_merge = LLMClient(config)
    llm_eval = LLMClient(config)
    taxonomy = load_taxonomy(config.taxonomy_path)

    # Score G0
    if config.verbose:
        console.print("[bold blue]Scoring Generation 0...[/]")
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        disable=not config.verbose,
    ) as progress:
        task = progress.add_task("Scoring G0", total=len(g0_statements))
        for s in g0_statements:
            progress.update(task, description=f"Scoring {s.id}: {s.text[:50]}...")
            score_statement(s, taxonomy, llm_eval, config)
            progress.advance(task)

    current_gen = Generation(
        number=0,
        statements=g0_statements,
        top_fitness=max((s.fitness or 0.0 for s in g0_statements), default=0.0),
        mean_fitness=mean(s.fitness or 0.0 for s in g0_statements) if g0_statements else 0.0,
    )
    all_generations = [current_gen]
    merge_edges: list[tuple[str, str, bool]] = []

    for t in range(1, config.max_generations + 1):
        prev_statements = current_gen.statements

        if config.verbose:
            console.print(
                f"\n[bold green]Generation {t}[/] — "
                f"{len(prev_statements)} statements, "
                f"{len(list(combinations(prev_statements, 2)))} pairs"
            )

        # Step 1: Exhaustive pairing
        pairs = list(combinations(prev_statements, 2))

        # Step 2: Merge all pairs
        candidates: list[Statement] = []
        merges_failed = 0

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
            disable=not config.verbose,
        ) as progress:
            task = progress.add_task("Merging", total=len(pairs))
            for s_a, s_b in pairs:
                progress.update(
                    task,
                    description=f"Merging {s_a.id} + {s_b.id}",
                )
                result = merge(s_a, s_b, llm_merge, config)
                merge_edges.append((s_a.id, s_b.id, not result.merge_failed))
                if result.child is not None:
                    result.child.id = f"g{t}_{len(candidates):02d}"
                    result.child.generation = t
                    candidates.append(result.child)
                else:
                    merges_failed += 1
                progress.advance(task)

        if not candidates:
            if config.verbose:
                console.print("[yellow]No successful merges — irreducibility reached.[/]")
            break

        # Step 3: Deduplicate
        pre_dedup = len(candidates)
        candidates = deduplicate(candidates, llm_eval, config.dedup_threshold)
        if config.verbose and len(candidates) < pre_dedup:
            console.print(
                f"  Dedup removed {pre_dedup - len(candidates)} duplicates"
            )

        # Step 4: Score all candidates
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
            disable=not config.verbose,
        ) as progress:
            task = progress.add_task("Scoring", total=len(candidates))
            for s in candidates:
                progress.update(task, description=f"Scoring {s.id}")
                score_statement(s, taxonomy, llm_eval, config)
                progress.advance(task)

        # Step 5: Cull
        candidates.sort(key=lambda s: s.fitness or 0.0, reverse=True)
        cutoff = max(1, int(len(candidates) * (1 - config.cull_fraction)))
        survivors = candidates[:cutoff]

        merges_succeeded = len(candidates)

        current_gen = Generation(
            number=t,
            statements=survivors,
            merges_attempted=len(pairs),
            merges_succeeded=merges_succeeded,
            merges_failed=len(pairs) - merges_succeeded,
            top_fitness=survivors[0].fitness if survivors else None,
            mean_fitness=mean(s.fitness or 0.0 for s in survivors) if survivors else None,
        )
        all_generations.append(current_gen)

        if config.verbose:
            top = survivors[0] if survivors else None
            console.print(
                f"  Survivors: {len(survivors)} | "
                f"Top fitness: {top.fitness:.4f}" if top and top.fitness else ""
            )

        # Step 6: Convergence check
        if len(survivors) == 1:
            if config.verbose:
                console.print("[bold green]Single survivor — converged![/]")
            break
        prev_top = all_generations[-2].top_fitness or 0
        curr_top = current_gen.top_fitness or 0
        if abs(curr_top - prev_top) < config.convergence_delta:
            if config.verbose:
                console.print("[bold yellow]Convergence delta reached — stopping.[/]")
            break

    # Build diagnostics
    condensate = current_gen.statements[0]
    concept_survival = compute_concept_survival(all_generations)
    scope_trajectory = [
        (g.number, g.top_fitness or 0.0) for g in all_generations
    ]
    fitness_trajectory = [
        (g.number, g.top_fitness or 0.0) for g in all_generations
    ]

    return RunResult(
        config=config.model_dump(),
        generations=all_generations,
        condensate=condensate,
        merge_graph_edges=merge_edges,
        concept_survival=concept_survival,
        scope_trajectory=scope_trajectory,
        fitness_trajectory=fitness_trajectory,
    )
