"""Standalone runner for the Antigravity Python SDK LP Agent."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from antigravity_sdk_agent import AntigravitySDKLPAgent
from core.formatter import format_lp_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Antigravity Python SDK LP Agent")
    parser.add_argument(
        "--file",
        type=Path,
        default=PROJECT_ROOT / "examples" / "transport_en.txt",
        help="Path to a text file containing the LP problem.",
    )
    args = parser.parse_args()

    problem_text = args.file.read_text(encoding="utf-8")
    agent = AntigravitySDKLPAgent()
    result = agent.model_problem(problem_text, verbose=True)

    print("\n" + result.markdown)

    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"{args.file.stem}_model.md"
    json_path = out_dir / f"{args.file.stem}_model.json"
    md_path.write_text(result.markdown, encoding="utf-8")
    json_path.write_text(format_lp_json(result.model), encoding="utf-8")
    print(f"Saved: {md_path} and {json_path}")


if __name__ == "__main__":
    main()
