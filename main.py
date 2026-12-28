"""Interactive CLI runner for the OR Agent (LP Modeling Agent)."""

from __future__ import annotations

import argparse
from pathlib import Path

from core.formatter import format_lp_json
from core.schemas import AgentResult

PROJECT_ROOT = Path(__file__).resolve().parent
EXAMPLES_DIR = PROJECT_ROOT / "examples"


def _list_examples() -> list[Path]:
    if not EXAMPLES_DIR.exists():
        return []
    return sorted(EXAMPLES_DIR.glob("*.txt"))


def _save_outputs(backend: str, result: AgentResult, stem: str) -> tuple[Path, Path]:
    agent_folder = "antigravity_sdk_agent" if backend == "antigravity" else "agnostic_agent"
    outputs_dir = PROJECT_ROOT / agent_folder / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    md_path = outputs_dir / f"{stem}_model.md"
    json_path = outputs_dir / f"{stem}_model.json"
    md_path.write_text(result.markdown, encoding="utf-8")
    json_path.write_text(format_lp_json(result.model), encoding="utf-8")
    return md_path, json_path


def _run_agent(backend: str, problem_text: str, verbose: bool = True) -> AgentResult:
    if backend == "agnostic":
        from agnostic_agent import AgnosticLPAgent

        agent = AgnosticLPAgent()
        return agent.model_problem(problem_text, verbose=verbose)
    if backend == "antigravity":
        from antigravity_sdk_agent import AntigravitySDKLPAgent

        agent = AntigravitySDKLPAgent()
        return agent.model_problem(problem_text, verbose=verbose)
    raise ValueError(f"Unknown backend: {backend}")


def _interactive_menu() -> tuple[str, str, str]:
    print("=== OR Agent — LP Modeling Agent ===")
    print("Select Agent Backend:")
    print("  1) Model-Agnostic Agent (agnostic_agent/)")
    print("  2) Antigravity Python SDK Agent (antigravity_sdk_agent/)")
    backend_choice = input("Backend [1/2, default=1]: ").strip() or "1"
    backend = "antigravity" if backend_choice == "2" else "agnostic"

    examples = _list_examples()
    print("\nSelect Problem Source:")
    for idx, path in enumerate(examples, start=1):
        print(f"  {idx}) Example: {path.name}")
    custom_idx = len(examples) + 1
    print(f"  {custom_idx}) Enter custom problem text")

    src_choice = input(f"Source [1-{custom_idx}, default=1]: ").strip() or "1"
    try:
        choice_num = int(src_choice)
    except ValueError:
        choice_num = 1

    if 1 <= choice_num <= len(examples):
        selected = examples[choice_num - 1]
        return backend, selected.read_text(encoding="utf-8"), selected.stem

    print("\nEnter your LP problem statement (press Enter on an empty line twice to finish):")
    lines: list[str] = []
    empty_streak = 0
    while True:
        line = input()
        if line == "":
            empty_streak += 1
            if empty_streak >= 2:
                break
            lines.append("")
        else:
            empty_streak = 0
            lines.append(line)
    problem_text = "\n".join(lines).strip()
    if not problem_text:
        raise SystemExit("No problem text provided. Exiting.")
    return backend, problem_text, "custom"


def main() -> None:
    parser = argparse.ArgumentParser(description="OR Agent — LP Modeling Agent CLI")
    parser.add_argument(
        "--backend",
        choices=["agnostic", "antigravity"],
        help="Agent backend to use.",
    )
    parser.add_argument(
        "--file",
        type=Path,
        help="Path to a text file containing the LP problem statement.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not save Markdown/JSON outputs.",
    )
    args = parser.parse_args()

    if args.backend and args.file:
        backend = args.backend
        problem_text = args.file.read_text(encoding="utf-8")
        stem = args.file.stem
    else:
        backend, problem_text, stem = _interactive_menu()

    print("\nRunning LP modeling agent...\n")
    result = _run_agent(backend, problem_text, verbose=True)

    print("\n" + "=" * 60)
    print(result.markdown)
    print("=" * 60)
    print(
        f"Done | provider={result.provider} | model={result.model_name} | "
        f"iterations={result.iterations} | valid={result.validation.is_valid}"
    )

    if not args.no_save:
        md_path, json_path = _save_outputs(backend, result, stem)
        print(f"Saved Markdown -> {md_path}")
        print(f"Saved JSON     -> {json_path}")


if __name__ == "__main__":
    main()
