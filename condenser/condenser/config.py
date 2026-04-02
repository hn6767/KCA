"""Configuration for the Knowledge Condensation Engine."""

from pydantic import BaseModel


class CondenserConfig(BaseModel):
    # LLM Provider
    provider: str = "openrouter"
    base_url: str = "https://openrouter.ai/api/v1"
    api_key_env: str = "OPENROUTER_API_KEY"
    model: str = "deepseek/deepseek-v3.2"
    merge_temperature: float = 0.7
    eval_temperature: float = 0.1

    # Taxonomy
    taxonomy_path: str = "taxonomies/default_50.json"

    # Tournament
    cull_fraction: float = 0.5
    convergence_delta: float = 0.01
    max_generations: int = 10

    # Deduplication
    dedup_threshold: float = 0.85

    # Merge
    merge_samples: int = 1

    # Complexity
    complexity_method: str = "gzip"

    # Output
    output_dir: str = "outputs"
    verbose: bool = True
