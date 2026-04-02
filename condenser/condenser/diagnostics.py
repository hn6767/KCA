"""Diagnostics: merge graph, concept survival, trajectory plots, summary report."""

import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

from .models import Generation, RunResult


def compute_concept_survival(generations: list[Generation]) -> dict[str, list[int]]:
    """For each unique concept, record which generation numbers it appeared in."""
    concept_gens: dict[str, list[int]] = {}

    for gen in generations:
        for stmt in gen.statements:
            if stmt.concepts:
                for concept in stmt.concepts:
                    if concept not in concept_gens:
                        concept_gens[concept] = []
                    if gen.number not in concept_gens[concept]:
                        concept_gens[concept].append(gen.number)

    # Sort by survival length descending
    return dict(
        sorted(concept_gens.items(), key=lambda x: len(x[1]), reverse=True)
    )


def build_merge_graph(
    edges: list[tuple[str, str, bool]],
    output_path: str,
) -> None:
    """Build and save merge compatibility graph as PNG and JSON."""
    G = nx.Graph()

    for id_a, id_b, succeeded in edges:
        G.add_node(id_a)
        G.add_node(id_b)
        G.add_edge(id_a, id_b, succeeded=succeeded)

    # Save adjacency as JSON
    json_path = Path(output_path).with_suffix(".json")
    adjacency = nx.node_link_data(G)
    with open(json_path, "w") as f:
        json.dump(adjacency, f, indent=2)

    # Visualize
    plt.figure(figsize=(12, 8))
    pos = nx.spring_layout(G, seed=42)

    green_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("succeeded")]
    red_edges = [(u, v) for u, v, d in G.edges(data=True) if not d.get("succeeded")]

    nx.draw_networkx_nodes(G, pos, node_color="lightblue", node_size=500)
    nx.draw_networkx_labels(G, pos, font_size=8)
    nx.draw_networkx_edges(G, pos, edgelist=green_edges, edge_color="green", alpha=0.7)
    nx.draw_networkx_edges(
        G, pos, edgelist=red_edges, edge_color="red", style="dashed", alpha=0.5
    )

    plt.title("Merge Compatibility Graph")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_trajectory(generations: list[Generation], output_path: str) -> None:
    """Plot fitness/scope trajectory and population size across generations."""
    gen_nums = [g.number for g in generations]
    top_fitness = [g.top_fitness or 0.0 for g in generations]
    mean_fitness = [g.mean_fitness or 0.0 for g in generations]
    pop_sizes = [len(g.statements) for g in generations]

    fig, ax1 = plt.subplots(figsize=(10, 6))

    ax1.set_xlabel("Generation")
    ax1.set_ylabel("Fitness", color="blue")
    ax1.plot(gen_nums, top_fitness, "b-o", label="Top Fitness", linewidth=2)
    ax1.plot(gen_nums, mean_fitness, "gray", linestyle="--", marker="s", label="Mean Fitness", alpha=0.7)
    ax1.tick_params(axis="y", labelcolor="blue")
    ax1.legend(loc="upper left")

    ax2 = ax1.twinx()
    ax2.set_ylabel("Population Size", color="orange")
    ax2.bar(gen_nums, pop_sizes, alpha=0.3, color="orange", label="Population")
    ax2.tick_params(axis="y", labelcolor="orange")
    ax2.legend(loc="upper right")

    plt.title("Condensation Trajectory")
    fig.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def generate_summary(run_result: RunResult, output_path: str) -> None:
    """Generate a markdown summary report of the condensation run."""
    lines = ["# Condensation Run Summary\n"]

    # G0 inputs
    g0 = run_result.generations[0]
    lines.append("## G0 Input Statements\n")
    for s in g0.statements:
        lines.append(f"- **{s.id}**: {s.text}")
        lines.append(f"  - Fitness: {s.fitness:.4f}" if s.fitness else "  - Fitness: N/A")
    lines.append("")

    # Each generation
    lines.append("## Generation Summary\n")
    for gen in run_result.generations:
        lines.append(f"### Generation {gen.number}")
        lines.append(f"- Population: {len(gen.statements)}")
        if gen.number > 0:
            lines.append(f"- Merges attempted: {gen.merges_attempted}")
            lines.append(f"- Merges succeeded: {gen.merges_succeeded}")
            lines.append(f"- Merges failed: {gen.merges_failed}")
        lines.append(f"- Top fitness: {gen.top_fitness:.4f}" if gen.top_fitness else "- Top fitness: N/A")
        lines.append(f"- Mean fitness: {gen.mean_fitness:.4f}" if gen.mean_fitness else "- Mean fitness: N/A")
        if gen.statements:
            top = max(gen.statements, key=lambda s: s.fitness or 0.0)
            lines.append(f"- Top statement: {top.text[:100]}...")
        lines.append("")

    # Final condensate
    c = run_result.condensate
    lines.append("## Final Condensate\n")
    lines.append(f"**{c.text}**\n")
    lines.append(f"- ID: {c.id}")
    lines.append(f"- Generation: {c.generation}")
    lines.append(f"- Breadth: {c.breadth}")
    lines.append(f"- Specificity: {c.specificity:.2f}" if c.specificity else "- Specificity: N/A")
    lines.append(f"- Premise cost: {c.premise_cost}")
    lines.append(f"- Gzip complexity: {c.complexity_gzip}")
    lines.append(f"- Scope: {c.scope:.4f}" if c.scope else "- Scope: N/A")
    lines.append(f"- Fitness: {c.fitness:.4f}" if c.fitness else "- Fitness: N/A")
    lines.append("")

    # Surviving concepts
    lines.append("## Surviving Concepts\n")
    final_gen = run_result.generations[-1]
    final_concepts = set()
    for s in final_gen.statements:
        if s.concepts:
            final_concepts.update(s.concepts)
    for concept in sorted(final_concepts):
        gens = run_result.concept_survival.get(concept, [])
        lines.append(f"- **{concept}** (present in generations: {gens})")
    lines.append("")

    # Incompatible pairs
    failed_merges = [
        (a, b) for a, b, success in run_result.merge_graph_edges if not success
    ]
    if failed_merges:
        lines.append("## Incompatible Pairs (Merge Failures)\n")
        for a, b in failed_merges:
            lines.append(f"- {a} <-> {b}")
        lines.append("")

    with open(output_path, "w") as f:
        f.write("\n".join(lines))
