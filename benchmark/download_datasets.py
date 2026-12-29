"""Download cleaned LP benchmark datasets (NL4Opt, MAMO Easy/Complex, NLP4LP) from antgroup/LLMOPT."""

from __future__ import annotations

import argparse
from pathlib import Path
from urllib.request import urlopen

BENCHMARK_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BENCHMARK_DIR / "datasets"

BASE_URL = "https://raw.githubusercontent.com/antgroup/LLMOPT/main/data/testset/"

DATASET_FILES: dict[str, str] = {
    "nl4opt": "nl4opt_test.jsonl",
    "mamo_easy": "mamo_easy_test.jsonl",
    "mamo_complex": "mamo_complex_test.jsonl",
    "nlp4lp": "nlp4lp.jsonl",
}


def download_dataset(name: str, *, force: bool = False) -> Path:
    """Download a single dataset `.jsonl` file into `benchmark/datasets/`."""
    if name not in DATASET_FILES:
        raise ValueError(f"Unknown dataset '{name}'. Choices: {list(DATASET_FILES.keys())}")

    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    filename = DATASET_FILES[name]
    dest = DATASETS_DIR / filename

    if dest.exists() and not force:
        return dest

    url = BASE_URL + filename
    print(f"[Download] Fetching {name} from {url} ...")
    with urlopen(url, timeout=30) as resp:
        data = resp.read()
    dest.write_bytes(data)
    print(f"[Download] Saved {dest} ({len(data):,} bytes)")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Download LP benchmark datasets")
    parser.add_argument(
        "--dataset",
        choices=[*DATASET_FILES.keys(), "all"],
        default="all",
        help="Which dataset to download (default: all).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if file already exists locally.",
    )
    args = parser.parse_args()

    targets = list(DATASET_FILES.keys()) if args.dataset == "all" else [args.dataset]
    for name in targets:
        download_dataset(name, force=args.force)


if __name__ == "__main__":
    main()
