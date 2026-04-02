"""Domain taxonomy loading."""

import json
from pathlib import Path


def load_taxonomy(taxonomy_path: str) -> list[str]:
    """Load domain taxonomy from a JSON file."""
    path = Path(taxonomy_path)
    if not path.is_absolute():
        # Resolve relative to package root
        path = Path(__file__).parent.parent / path
    with open(path) as f:
        return json.load(f)
