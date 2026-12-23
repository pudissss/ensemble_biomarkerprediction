"""Backward-compatible entry point for inspecting the local OLIVES cache."""

from pathlib import Path

from olives_audit import load_cached_dataset

PROJECT_DIR = Path(__file__).resolve().parent
CACHE_ROOT = PROJECT_DIR / "downloads" / "huggingface_cache"

if __name__ == "__main__":
    olives = load_cached_dataset(CACHE_ROOT)
    print(f"Loaded {olives.num_rows} cached rows with columns: {olives.column_names}")
    print(f"First row VMT value: {olives[0]['VMT']}")
