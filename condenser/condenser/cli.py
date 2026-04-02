"""CLI entrypoint for the Knowledge Condensation Engine."""

import json
import logging
from datetime import datetime
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

from .config import CondenserConfig
from .diagnostics import build_merge_graph, generate_summary, plot_trajectory
from .models import Generation, RunResult, Statement
from .tournament import run_condensation

console = Console()

PROVIDER_PRESETS = {
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
    },
    "anthropic": {
        "base_url": "https://api.anthropic.com/v1",
        "api_key_env": "ANTHROPIC_API_KEY",
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "api_key_env": "DEEPSEEK_API_KEY",
    },
}


@click.group()
def cli():
    """Knowledge Condensation Engine"""


@cli.command()
@click.argument("input_file", type=click.Path(exists=True))
@click.option("--cull", default=0.5, help="Cull fraction (0-1)")
@click.option("--max-gen", default=10, help="Max generations")
@click.option(
    "--provider",
    default="openrouter",
    type=click.Choice(["openrouter", "anthropic", "deepseek"]),
)
@click.option("--model", default=None, help="Model identifier (defaults per provider)")
@click.option("--merge-samples", default=1, help="Merge attempts per pair")
@click.option("--taxonomy", default="taxonomies/default_50.json")
@click.option("--verbose/--quiet", default=True)
@click.option("--output-dir", default="outputs", help="Output directory")
def run(input_file, cull, max_gen, provider, model, merge_samples, taxonomy, verbose, output_dir):
    """Run condensation on a set of statements."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    # Load input
    with open(input_file) as f:
        data = json.load(f)

    raw_statements = data["statements"]
    g0_statements = [
        Statement(
            id=f"g0_{i:02d}",
            text=text,
            generation=0,
        )
        for i, text in enumerate(raw_statements)
    ]

    # Build config
    preset = PROVIDER_PRESETS[provider]
    config = CondenserConfig(
        provider=provider,
        base_url=preset["base_url"],
        api_key_env=preset["api_key_env"],
        model=model or ("deepseek/deepseek-v3.2" if provider == "openrouter" else
                        "claude-sonnet-4-20250514" if provider == "anthropic" else
                        "deepseek-chat"),
        merge_temperature=0.7,
        eval_temperature=0.1,
        taxonomy_path=taxonomy,
        cull_fraction=cull,
        max_generations=max_gen,
        merge_samples=merge_samples,
        verbose=verbose,
        output_dir=output_dir,
    )

    if verbose:
        console.print(f"[bold]Provider:[/] {provider}")
        console.print(f"[bold]Model:[/] {config.model}")
        console.print(f"[bold]Statements:[/] {len(g0_statements)}")
        console.print()

    # Run tournament
    result = run_condensation(g0_statements, config)

    # Save outputs
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(output_dir) / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Config
    with open(run_dir / "config.json", "w") as f:
        json.dump(result.config, f, indent=2)

    # Generations
    with open(run_dir / "generations.json", "w") as f:
        json.dump(
            [g.model_dump() for g in result.generations],
            f,
            indent=2,
        )

    # Merge graph
    with open(run_dir / "merge_graph.json", "w") as f:
        json.dump(
            [{"a": a, "b": b, "succeeded": s} for a, b, s in result.merge_graph_edges],
            f,
            indent=2,
        )

    # Concept survival
    with open(run_dir / "concept_survival.json", "w") as f:
        json.dump(result.concept_survival, f, indent=2)

    # Scope trajectory
    with open(run_dir / "scope_trajectory.json", "w") as f:
        json.dump(
            [{"generation": g, "top_fitness": fit} for g, fit in result.scope_trajectory],
            f,
            indent=2,
        )

    # Print final summary
    console.print("\n[bold green]═══ CONDENSATION COMPLETE ═══[/]\n")

    table = Table(title="Final Condensate")
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="white")

    c = result.condensate
    table.add_row("ID", c.id)
    table.add_row("Generation", str(c.generation))
    table.add_row("Text", c.text)
    table.add_row("Breadth", f"{c.breadth}" if c.breadth is not None else "N/A")
    table.add_row("Specificity", f"{c.specificity:.2f}" if c.specificity is not None else "N/A")
    table.add_row("Premise Cost", str(c.premise_cost) if c.premise_cost is not None else "N/A")
    table.add_row("Gzip Complexity", f"{c.complexity_gzip}" if c.complexity_gzip is not None else "N/A")
    table.add_row("Scope", f"{c.scope:.4f}" if c.scope is not None else "N/A")
    table.add_row("Fitness", f"{c.fitness:.4f}" if c.fitness is not None else "N/A")
    console.print(table)

    console.print(f"\n[dim]Results saved to {run_dir}[/]")


@cli.command()
@click.argument("run_dir", type=click.Path(exists=True))
def report(run_dir):
    """Generate visualizations from a completed run."""
    run_path = Path(run_dir)

    # Load generations
    with open(run_path / "generations.json") as f:
        gen_data = json.load(f)
    generations = [Generation(**g) for g in gen_data]

    # Load merge graph edges
    with open(run_path / "merge_graph.json") as f:
        edge_data = json.load(f)
    edges = [(e["a"], e["b"], e["succeeded"]) for e in edge_data]

    # Load concept survival
    with open(run_path / "concept_survival.json") as f:
        concept_survival = json.load(f)

    # Load scope trajectory
    with open(run_path / "scope_trajectory.json") as f:
        traj_data = json.load(f)
    scope_trajectory = [(t["generation"], t["top_fitness"]) for t in traj_data]

    # Load config
    with open(run_path / "config.json") as f:
        config = json.load(f)

    # Build RunResult for summary generation
    condensate = generations[-1].statements[0] if generations[-1].statements else generations[0].statements[0]
    run_result = RunResult(
        config=config,
        generations=generations,
        condensate=condensate,
        merge_graph_edges=edges,
        concept_survival=concept_survival,
        scope_trajectory=scope_trajectory,
        fitness_trajectory=scope_trajectory,
    )

    # Generate merge graph PNG
    merge_graph_path = str(run_path / "merge_graph.png")
    build_merge_graph(edges, merge_graph_path)
    console.print(f"[green]Merge graph saved to {merge_graph_path}[/]")

    # Generate trajectory plot
    trajectory_path = str(run_path / "trajectory.png")
    plot_trajectory(generations, trajectory_path)
    console.print(f"[green]Trajectory plot saved to {trajectory_path}[/]")

    # Generate summary
    summary_path = str(run_path / "summary.md")
    generate_summary(run_result, summary_path)
    console.print(f"[green]Summary saved to {summary_path}[/]")


if __name__ == "__main__":
    cli()
