"""Standalone runner for the Model-Agnostic LP Agent (supports text files and images)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agnostic_agent import AgnosticLPAgent
from core.formatter import format_lp_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Model-Agnostic LP Agent (text & image)")
    parser.add_argument(
        "--file",
        type=Path,
        default=None,
        help="Path to a text file containing the LP problem.",
    )
    parser.add_argument(
        "--image",
        type=Path,
        action="append",
        default=[],
        help="Path to an image of the LP problem (can be passed multiple times).",
    )
    parser.add_argument(
        "--note",
        type=str,
        default="",
        help="Optional extra text instructions alongside an image.",
    )
    parser.add_argument(
        "--no-solve",
        action="store_true",
        help="Skip numerical solving with SciPy HiGHS.",
    )
    args = parser.parse_args()

    if not args.file and not args.image:
        args.file = PROJECT_ROOT / "examples" / "production_fa.txt"

    problem_text = args.file.read_text(encoding="utf-8") if args.file else ""
    if args.note:
        problem_text = f"{problem_text}\n\n{args.note}".strip()

    stem = args.file.stem if args.file else args.image[0].stem
    agent = AgnosticLPAgent()
    result = agent.model_problem(
        problem_text,
        image_paths=args.image,
        solve=not args.no_solve,
        verbose=True,
    )

    print("\n" + result.markdown)

    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"{stem}_model.md"
    json_path = out_dir / f"{stem}_model.json"
    md_path.write_text(result.markdown, encoding="utf-8")
    json_path.write_text(format_lp_json(result.model), encoding="utf-8")
    print(f"Saved: {md_path} and {json_path}")


if __name__ == "__main__":
    main()
