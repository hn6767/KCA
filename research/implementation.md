# Knowledge Condensation Engine — Implementation Spec

## Overview

Build a Python CLI tool called `condenser` that takes a set of knowledge statements, runs an evolutionary tournament of pairwise merging, scoring, and culling, and outputs a maximally condensed knowledge statement plus diagnostics.

The LLM does both merging and grading. Gzip handles Kolmogorov approximation. Everything is logged for reproducibility.

---

## Project Structure

```
condenser/
├── pyproject.toml
├── README.md
├── condenser/
│   ├── __init__.py
│   ├── cli.py              # CLI entrypoint
│   ├── config.py            # Config dataclass + defaults
│   ├── models.py            # Core data structures
│   ├── llm.py               # LLM client abstraction
│   ├── operators/
│   │   ├── __init__.py
│   │   ├── merge.py         # Merge operator
│   │   ├── scope.py         # Scope calculator (breadth, specificity, premise cost)
│   │   ├── complexity.py    # Kolmogorov approximation (gzip + concept count)
│   │   └── fitness.py       # Combined fitness function
│   ├── tournament.py        # Main condensation loop
│   ├── dedup.py             # Semantic deduplication
│   ├── diagnostics.py       # Merge graph, concept survival, scope trajectory
│   └── taxonomy.py          # Domain taxonomy definitions
├── taxonomies/
│   └── default_50.json      # Default 50-domain taxonomy
├── examples/
│   └── epistemology_g0.json # The 10 knowledge condensation statements from our conversation
└── outputs/                 # Generated per run
    └── run_<timestamp>/
        ├── config.json
        ├── generations.json
        ├── merge_graph.json
        ├── concept_survival.json
        ├── scope_trajectory.json
        └── summary.md
```

---

## Dependencies

```toml
[project]
name = "condenser"
requires-python = ">=3.11"
dependencies = [
    "openai>=1.0.0",
    "click>=8.0",
    "pydantic>=2.0",
    "networkx>=3.0",
    "matplotlib>=3.8",
    "rich>=13.0",
]
```

Use the OpenAI Python SDK pointed at OpenRouter (OpenAI-compatible API). Default model: `deepseek/deepseek-v3.2` via OpenRouter ($0.26/M input, $0.38/M output). Allow model and provider override via config.

---

## Core Data Structures (`models.py`)

```python
from pydantic import BaseModel

class Statement(BaseModel):
    id: str                          # Unique ID, e.g. "g0_01", "g1_03"
    text: str                        # The natural language statement
    generation: int                  # Which generation this belongs to
    parent_ids: list[str]            # IDs of the two parents (empty for G0)
    concepts: list[str] | None       # Extracted independent concepts (filled by premise cost evaluator)
    breadth_hits: dict[str, str] | None  # domain -> prediction (filled by scope calculator)
    specificity_scores: dict[str, int] | None  # domain -> 1-4 score
    breadth: float | None
    specificity: float | None
    premise_cost: int | None
    complexity_gzip: float | None
    complexity_concepts: int | None
    scope: float | None
    fitness: float | None

class MergeResult(BaseModel):
    parent_a: str                    # ID
    parent_b: str                    # ID
    child: Statement | None          # None if merge failed
    merge_failed: bool
    failure_reason: str | None       # Why the merge was incompatible

class Generation(BaseModel):
    number: int
    statements: list[Statement]
    merges_attempted: int
    merges_succeeded: int
    merges_failed: int
    top_fitness: float | None
    mean_fitness: float | None

class RunResult(BaseModel):
    config: dict
    generations: list[Generation]
    condensate: Statement            # Final survivor
    merge_graph_edges: list[tuple[str, str, bool]]  # (id_a, id_b, succeeded)
    concept_survival: dict[str, list[int]]  # concept -> list of generation numbers where it appeared
    scope_trajectory: list[tuple[int, float]]  # (generation, top_scope)
    fitness_trajectory: list[tuple[int, float]]
```

---

## Config (`config.py`)

```python
from pydantic import BaseModel

class CondenserConfig(BaseModel):
    # LLM Provider
    provider: str = "openrouter"                          # "openrouter" | "anthropic" | "openai"
    base_url: str = "https://openrouter.ai/api/v1"       # OpenRouter endpoint
    api_key_env: str = "OPENROUTER_API_KEY"               # Env var name for the API key
    model: str = "deepseek/deepseek-v3.2"                 # Default: DeepSeek V3.2 via OpenRouter
    merge_temperature: float = 0.7      # Higher = more creative merges
    eval_temperature: float = 0.1       # Lower = more deterministic grading
    
    # Taxonomy
    taxonomy_path: str = "taxonomies/default_50.json"
    
    # Tournament
    cull_fraction: float = 0.5          # Kill bottom 50%
    convergence_delta: float = 0.01     # Stop if top fitness improves by less than this
    max_generations: int = 10           # Safety cap
    
    # Deduplication
    dedup_threshold: float = 0.85       # Cosine similarity threshold for "same statement"
    
    # Merge
    merge_samples: int = 1             # How many merge attempts per pair (>1 = sample best)
    
    # Complexity
    complexity_method: str = "gzip"    # "gzip" | "concepts" | "both"
    
    # Output
    output_dir: str = "outputs"
    verbose: bool = True
```

### Supported Provider Presets

| Provider | `base_url` | `api_key_env` | `model` | Cost (10-stmt run) |
|----------|-----------|---------------|---------|---------------------|
| OpenRouter (DeepSeek V3.2) | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` | `deepseek/deepseek-v3.2` | ~$0.45 |
| OpenRouter (Sonnet) | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` | `anthropic/claude-sonnet-4` | ~$8 |
| Anthropic Direct | `https://api.anthropic.com/v1` | `ANTHROPIC_API_KEY` | `claude-sonnet-4-20250514` | ~$8 |
| DeepSeek Direct | `https://api.deepseek.com/v1` | `DEEPSEEK_API_KEY` | `deepseek-chat` | ~$0.30 |

---

## LLM Client (`llm.py`)

Thin wrapper around the OpenAI SDK pointed at OpenRouter. All LLM calls go through this layer. Since OpenRouter is OpenAI-compatible, this also works with Anthropic, DeepSeek direct, or any OpenAI-compatible endpoint by changing `base_url`.

```python
import os
from openai import OpenAI

class LLMClient:
    def __init__(self, config: CondenserConfig):
        self.client = OpenAI(
            base_url=config.base_url,
            api_key=os.environ[config.api_key_env],
        )
        self.model = config.model
        # OpenRouter-specific: optional headers for leaderboard tracking
        self.extra_headers = {}
        if config.provider == "openrouter":
            self.extra_headers = {
                "HTTP-Referer": "https://github.com/condenser",
                "X-Title": "Knowledge Condenser",
            }

    def complete(self, system: str, user: str, temperature: float = 0.3, max_tokens: int = 2000) -> str:
        """Single completion. Returns the text content."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            extra_headers=self.extra_headers,
        )
        return response.choices[0].message.content

    def complete_json(self, system: str, user: str, temperature: float = 0.1, max_tokens: int = 2000) -> dict:
        """Completion with JSON parsing. System prompt must instruct JSON-only output."""
        raw = self.complete(system, user, temperature, max_tokens)
        # Strip markdown fences if present
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1]  # remove opening fence
            cleaned = cleaned.rsplit("```", 1)[0]  # remove closing fence
        cleaned = cleaned.strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            # Retry once: ask the model to fix its JSON
            fix_response = self.complete(
                system="Fix the following malformed JSON. Return ONLY valid JSON, nothing else.",
                user=cleaned,
                temperature=0.0,
                max_tokens=max_tokens,
            )
            return json.loads(fix_response.strip().removeprefix("```json").removesuffix("```").strip())
```

### Environment Setup
```bash
# For OpenRouter (default)
export OPENROUTER_API_KEY="sk-or-..."

# For Anthropic direct (alternative)
export ANTHROPIC_API_KEY="sk-ant-..."

# For DeepSeek direct (alternative)
export DEEPSEEK_API_KEY="sk-..."
```

---

## Merge Operator (`operators/merge.py`)

### Function Signature
```python
def merge(s_a: Statement, s_b: Statement, llm: LLMClient, config: CondenserConfig) -> MergeResult:
```

### LLM Prompt (merge)
```
SYSTEM:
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

Respond with ONLY the JSON object. No markdown, no preamble.

USER:
Statement A: {s_a.text}

Statement B: {s_b.text}
```

### Post-Merge Validation
After a successful merge, immediately run the premise cost evaluator on the merged statement and on the union of parents' concepts. If `|C(merged)| >= |C(s_a) ∪ C(s_b)|`, the compression constraint failed — discard the merge and mark as failed with reason "compression constraint violated."

### Multiple Samples
If `config.merge_samples > 1`, run the merge N times at `merge_temperature` and keep the result with the highest post-scoring fitness. This addresses the stochasticity concern.

---

## Scope Calculator (`operators/scope.py`)

### Breadth + Specificity (single batched call per statement)

Rather than 50 separate LLM calls per statement per domain, batch the evaluation.

```python
def evaluate_scope(statement: Statement, taxonomy: list[str], llm: LLMClient, config: CondenserConfig) -> Statement:
```

### LLM Prompt (scope evaluation)
```
SYSTEM:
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

Be STRICT. Only mark "applies": true if the principle genuinely generates a non-trivial, falsifiable prediction in that domain. Err on the side of "no" over making a stretch.

USER:
Principle: {statement.text}

Domains:
{newline-separated list of taxonomy domains}
```

### Computing Breadth and Specificity
```python
breadth = sum(1 for e in evaluations.values() if e["applies"])
specificity = mean(e["specificity"] for e in evaluations.values() if e["applies"])  # handle zero-division
```

Store the raw evaluations dict on the Statement object for diagnostics.

---

## Premise Cost (`operators/scope.py`)

### LLM Prompt (premise extraction)
```
SYSTEM:
You are a logical analyst. Given a knowledge statement, extract every INDEPENDENT concept or assumption it requires.

Rules:
- Two concepts are independent if neither is derivable from the other within the statement's own framework.
- Count fundamental primitives, not surface-level words. "Compression" and "encoding" might be one concept if one implies the other in context.
- Be precise. List each concept as a short phrase.

Respond with ONLY a JSON object:
{"concepts": ["concept1", "concept2", ...]}

No markdown, no preamble.

USER:
Statement: {statement.text}
```

```python
premise_cost = len(concepts)
```

Store the concepts list on the Statement for concept survival tracking.

---

## Complexity Approximation (`operators/complexity.py`)

```python
import gzip

def kolmogorov_gzip(text: str) -> float:
    """Approximate Kolmogorov complexity via gzip compression ratio."""
    text_bytes = text.encode("utf-8")
    compressed = gzip.compress(text_bytes, compresslevel=9)
    return len(compressed)

def kolmogorov_concepts(statement: Statement) -> int:
    """Concept-count complexity. Requires premise extraction to have run."""
    return len(statement.concepts) if statement.concepts else 0
```

---

## Fitness (`operators/fitness.py`)

```python
def compute_fitness(statement: Statement) -> float:
    """
    Fitness = Scope / Complexity
    Scope = (Breadth * Specificity) / Premise_Cost
    
    Guards:
    - If premise_cost == 0: statement is a tautology, fitness = 0
    - If breadth == 0: statement applies nowhere, fitness = 0
    - If complexity == 0: shouldn't happen with gzip, but guard anyway
    """
    if statement.premise_cost == 0 or statement.breadth == 0 or statement.complexity_gzip == 0:
        return 0.0
    
    scope = (statement.breadth * statement.specificity) / statement.premise_cost
    fitness = scope / statement.complexity_gzip
    
    statement.scope = scope
    statement.fitness = fitness
    return fitness
```

---

## Semantic Deduplication (`dedup.py`)

Use the LLM to check if two statements are semantically equivalent, since we don't want to add an embedding model dependency. Batch comparisons where possible.

```python
def deduplicate(statements: list[Statement], llm: LLMClient, threshold: float) -> list[Statement]:
```

### LLM Prompt (dedup)
```
SYSTEM:
You are comparing knowledge statements for semantic equivalence.
Two statements are equivalent if they make the same core claim, even if worded differently.
Rate their similarity from 0.0 (completely different) to 1.0 (same claim, different words).

Respond with ONLY: {"similarity": <float>}

USER:
Statement A: {s_a.text}
Statement B: {s_b.text}
```

If `similarity >= threshold`, keep the one with shorter text (lower gzip complexity) and discard the other.

For efficiency: only compare within the same generation's candidates. Don't compare across generations.

---

## Main Tournament Loop (`tournament.py`)

```python
from itertools import combinations

def run_condensation(g0_statements: list[Statement], config: CondenserConfig) -> RunResult:
    """
    Main loop. Returns full run result with diagnostics.
    """
    llm_merge = LLMClient(config)  # Could use different configs for merge vs eval
    llm_eval = LLMClient(config)
    taxonomy = load_taxonomy(config.taxonomy_path)
    
    # Score G0
    for s in g0_statements:
        score_statement(s, taxonomy, llm_eval, config)
    
    current_gen = Generation(number=0, statements=g0_statements, ...)
    all_generations = [current_gen]
    merge_edges = []
    
    for t in range(1, config.max_generations + 1):
        prev_statements = current_gen.statements
        
        # Step 1: Exhaustive pairing
        pairs = list(combinations(prev_statements, 2))
        
        # Step 2: Merge all pairs
        candidates = []
        for s_a, s_b in pairs:
            result = merge(s_a, s_b, llm_merge, config)
            merge_edges.append((s_a.id, s_b.id, not result.merge_failed))
            if result.child is not None:
                result.child.id = f"g{t}_{len(candidates):02d}"
                result.child.generation = t
                candidates.append(result.child)
        
        if not candidates:
            # No successful merges — we've hit irreducibility
            break
        
        # Step 3: Deduplicate
        candidates = deduplicate(candidates, llm_eval, config.dedup_threshold)
        
        # Step 4: Score all candidates
        for s in candidates:
            score_statement(s, taxonomy, llm_eval, config)
        
        # Step 5: Cull
        candidates.sort(key=lambda s: s.fitness, reverse=True)
        cutoff = max(1, int(len(candidates) * (1 - config.cull_fraction)))
        survivors = candidates[:cutoff]
        
        current_gen = Generation(
            number=t,
            statements=survivors,
            merges_attempted=len(pairs),
            merges_succeeded=len([c for c in candidates]),
            merges_failed=len(pairs) - len([c for c in candidates]),
            top_fitness=survivors[0].fitness if survivors else None,
            mean_fitness=mean(s.fitness for s in survivors) if survivors else None,
        )
        all_generations.append(current_gen)
        
        # Step 6: Convergence check
        if len(survivors) == 1:
            break
        prev_top = all_generations[-2].top_fitness or 0
        curr_top = current_gen.top_fitness or 0
        if abs(curr_top - prev_top) < config.convergence_delta:
            break
    
    # Build diagnostics
    condensate = current_gen.statements[0]
    concept_survival = compute_concept_survival(all_generations)
    scope_trajectory = [(g.number, g.top_fitness) for g in all_generations]
    
    return RunResult(
        config=config.model_dump(),
        generations=all_generations,
        condensate=condensate,
        merge_graph_edges=merge_edges,
        concept_survival=concept_survival,
        scope_trajectory=scope_trajectory,
        fitness_trajectory=scope_trajectory,  # same structure
    )


def score_statement(s: Statement, taxonomy: list[str], llm: LLMClient, config: CondenserConfig):
    """Run all evaluators on a statement and populate its fields."""
    evaluate_scope(s, taxonomy, llm, config)        # fills breadth, specificity, breadth_hits, specificity_scores
    extract_premises(s, llm, config)                 # fills concepts, premise_cost
    s.complexity_gzip = kolmogorov_gzip(s.text)
    s.complexity_concepts = len(s.concepts)
    compute_fitness(s)
```

---

## Diagnostics (`diagnostics.py`)

### Merge Compatibility Graph
```python
def build_merge_graph(edges: list[tuple[str, str, bool]]) -> nx.Graph:
    """
    Nodes = statement IDs (G0 only for the initial graph).
    Green edges = successful merge. Red edges = failed merge.
    Visualize with networkx + matplotlib.
    """
```
Output: PNG image of the graph + JSON adjacency list.

### Concept Survival Analysis
```python
def compute_concept_survival(generations: list[Generation]) -> dict[str, list[int]]:
    """
    For each unique concept extracted from any statement in any generation,
    record which generation numbers it appeared in.
    Concepts appearing in the final generation are "survivors."
    """
```
Output: JSON mapping concept -> [gen_numbers], sorted by survival length descending.

### Scope Trajectory Plot
```python
def plot_trajectory(generations: list[Generation], output_path: str):
    """
    X-axis: generation number
    Y-axis (dual): top fitness (blue), mean fitness (gray), top scope (green)
    Also plot |generation| as bar chart on secondary axis to show population decline.
    """
```
Output: PNG chart.

### Summary Report
Auto-generate a markdown summary:
- G0 input statements
- For each generation: population size, top statement + fitness, merges attempted/succeeded
- Final condensate with full scoring breakdown
- List of surviving concepts
- List of incompatible pairs (merge failures)

---

## Domain Taxonomy (`taxonomies/default_50.json`)

```json
[
    "Classical mechanics",
    "Quantum mechanics",
    "Thermodynamics",
    "Electromagnetism",
    "General relativity",
    "Organic chemistry",
    "Molecular biology",
    "Evolutionary biology",
    "Ecology",
    "Neuroscience",
    "Cognitive psychology",
    "Developmental psychology",
    "Microeconomics",
    "Macroeconomics",
    "Game theory",
    "Political science",
    "Sociology",
    "Anthropology",
    "Linguistics",
    "Philosophy of mind",
    "Epistemology",
    "Ethics",
    "Computer science (algorithms)",
    "Machine learning",
    "Information theory",
    "Number theory",
    "Topology",
    "Statistics",
    "Materials science",
    "Electrical engineering",
    "Civil engineering",
    "Medicine (clinical)",
    "Epidemiology",
    "Genetics",
    "Astronomy",
    "Geology",
    "Oceanography",
    "Climate science",
    "Agriculture",
    "Education theory",
    "Law",
    "History",
    "Art theory",
    "Music theory",
    "Architecture",
    "Urban planning",
    "Network science",
    "Systems biology",
    "Pharmacology",
    "Robotics"
]
```

---

## CLI (`cli.py`)

```python
@click.group()
def cli():
    """Knowledge Condensation Engine"""

@cli.command()
@click.argument("input_file", type=click.Path(exists=True))
@click.option("--cull", default=0.5, help="Cull fraction (0-1)")
@click.option("--max-gen", default=10, help="Max generations")
@click.option("--provider", default="openrouter", type=click.Choice(["openrouter", "anthropic", "deepseek"]))
@click.option("--model", default="deepseek/deepseek-v3.2", help="Model identifier")
@click.option("--merge-samples", default=1, help="Merge attempts per pair")
@click.option("--taxonomy", default="taxonomies/default_50.json")
@click.option("--verbose/--quiet", default=True)
def run(input_file, cull, max_gen, provider, model, merge_samples, taxonomy, verbose):
    """Run condensation on a set of statements."""
    # Map provider to base_url and api_key_env if not overridden
    # Load G0 from JSON file
    # Build config
    # Run tournament
    # Save outputs to outputs/run_<timestamp>/
    # Print summary to console with rich

@cli.command()
@click.argument("run_dir", type=click.Path(exists=True))
def report(run_dir):
    """Generate visualizations from a completed run."""
    # Load run results
    # Generate merge graph PNG
    # Generate trajectory plot PNG
    # Generate summary.md
```

### Input File Format
```json
{
    "statements": [
        "The true complexity of a phenomenon is the length of the shortest program that generates it.",
        "The best model minimizes the combined cost of encoding the model plus the data given the model.",
        "..."
    ],
    "metadata": {
        "source": "Epistemology of knowledge condensation",
        "date": "2026-04-01"
    }
}
```

---

## API Cost Estimation

Per statement scored: 1 LLM call (scope, ~2K tokens) + 1 LLM call (premises, ~500 tokens) ≈ 2.5K tokens

Per merge: 1 LLM call (~1K tokens)

Per dedup comparison: 1 LLM call (~300 tokens)

**For the 10-statement example (~500-800 API calls, ~1.5M tokens):**

| Provider / Model | Input Cost | Output Cost | Estimated Total |
|-----------------|-----------|-------------|-----------------|
| **OpenRouter / DeepSeek V3.2 (default)** | 1M × $0.26 = $0.26 | 0.5M × $0.38 = $0.19 | **~$0.45** |
| DeepSeek Direct | 1M × $0.14 = $0.14 | 0.5M × $0.28 = $0.14 | **~$0.28** |
| OpenRouter / Sonnet 4 | 1M × $3.00 = $3.00 | 0.5M × $15.00 = $7.50 | **~$10.50** |
| Anthropic Direct / Sonnet 4 | 1M × $3.00 = $3.00 | 0.5M × $15.00 = $7.50 | **~$10.50** |

**Robustness testing (20 runs to check attractor stability):**
- DeepSeek V3.2: 20 × $0.45 = **~$9 total**
- Sonnet 4: 20 × $10.50 = **~$210 total**

DeepSeek is the recommended default for iteration and experimentation. Use Sonnet for a final "gold standard" run to compare condensate quality.

---

## Example Input File (`examples/epistemology_g0.json`)

```json
{
    "statements": [
        "The true complexity of a phenomenon is the length of the shortest program that generates it.",
        "The best model minimizes the combined cost of encoding the model plus the data given the model.",
        "The ideal learner assigns higher probability to shorter generating programs.",
        "Explanation is the reduction of the number of independently acceptable premises needed to account for phenomena.",
        "When the same abstract structure explains phenomena across unrelated domains, that convergence is strong evidence of truth.",
        "A good explanation is one where no detail can be changed without destroying its explanatory power.",
        "Understanding deepens by finding universal structural mappings that reveal equivalences across different domains.",
        "The generative act of knowledge is hypothesizing the simplest latent structure that would make observations expected.",
        "Given a constraint on representation size, optimal compression preserves the maximum meaningful signal while discarding noise.",
        "A representation is fully condensed when further application of the compression operator returns the same representation."
    ],
    "metadata": {
        "source": "Philosophy of knowledge condensation — initial principles",
        "date": "2026-04-01"
    }
}
```

---

## Execution Order for Claude Code

1. Initialize project structure with `pyproject.toml` and package layout
2. Implement `models.py` (all Pydantic models exactly as specified)
3. Implement `config.py`
4. Implement `llm.py` (OpenAI SDK wrapper pointed at OpenRouter, with retry logic and JSON parsing)
5. Implement `taxonomy.py` (just loads JSON) and create `taxonomies/default_50.json`
6. Implement `operators/complexity.py` (gzip — no LLM needed, easy to test first)
7. Implement `operators/scope.py` (breadth, specificity, premise extraction)
8. Implement `operators/fitness.py`
9. Implement `operators/merge.py`
10. Implement `dedup.py`
11. Implement `tournament.py` (the main loop, wiring everything together)
12. Implement `diagnostics.py` (merge graph, concept survival, trajectory plots)
13. Implement `cli.py`
14. Create `examples/epistemology_g0.json`
15. Test end-to-end with the example input

### Testing Strategy
- Unit test `complexity.py` with known strings (no API needed)
- Unit test `fitness.py` with mock Statement objects
- Integration test the full pipeline with the 10-statement example
- Verify merge constraint checking (compression, subsumption, non-vacuity)
- Verify convergence termination

### Key Implementation Notes
- Add exponential backoff retry on API rate limits (3 retries, 2/4/8 second delays). OpenRouter has a 100 req/60s throttle — respect it.
- Log every LLM call (prompt hash + response + cost from OpenRouter's `usage` field) to a JSONL file for reproducibility
- Use `rich` for console progress bars during the tournament (show pairs being merged, scoring progress)
- All LLM prompts use temperature 0.1 for evaluation, 0.7 for merging
- If a JSON parse fails after retry, log the raw response and treat as merge failure / evaluation failure with null scores
- The LLM client uses the OpenAI SDK (`openai` package) since OpenRouter is OpenAI-compatible. This means the same client works for OpenRouter, DeepSeek direct, or any OpenAI-compatible provider — just change `base_url` and `api_key_env` in config.
- All prompts are defined as string constants/templates near the functions that use them, not in a separate prompts file. This keeps prompts close to the logic that interprets them.