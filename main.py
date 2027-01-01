"""Interactive CLI runner for the OR Agent (LP Modeling Agent — text & image)."""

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


def _run_agent(
    backend: str,
    problem_text: str,
    image_paths: list[Path] | None = None,
    solve: bool = True,
    verbose: bool = True,
) -> AgentResult:
    if backend == "agnostic":
        from agnostic_agent import AgnosticLPAgent

        agent = AgnosticLPAgent()
        return agent.model_problem(
            problem_text, image_paths=image_paths, solve=solve, verbose=verbose
        )
    if backend == "antigravity":
        if image_paths:
            raise ValueError(
                "Direct image input is currently wired to `--backend agnostic`. "
                "Run with `--backend agnostic --image <path>`."
            )
        from antigravity_sdk_agent import AntigravitySDKLPAgent

        agent = AntigravitySDKLPAgent()
        return agent.model_problem(problem_text, verbose=verbose)
    raise ValueError(f"Unknown backend: {backend}")


def _interactive_menu() -> tuple[str, str, list[Path], str]:
    print("=== OR Agent — LP Modeling Agent ===")
    print("Select Agent Backend:")
    print("  1) Model-Agnostic Agent (agnostic_agent/ — supports Text + Images)")
    print("  2) Antigravity Python SDK Agent (antigravity_sdk_agent/ — Text)")
    backend_choice = input("Backend [1/2, default=1]: ").strip() or "1"
    backend = "antigravity" if backend_choice == "2" else "agnostic"

    examples = _list_examples()
    print("\nSelect Problem Source:")
    for idx, path in enumerate(examples, start=1):
        print(f"  {idx}) Example text: {path.name}")
    custom_text_idx = len(examples) + 1
    image_idx = len(examples) + 2
    print(f"  {custom_text_idx}) Enter custom problem text")
    print(f"  {image_idx}) Provide an image path (PNG/JPG/WEBP)")

    src_choice = input(f"Source [1-{image_idx}, default=1]: ").strip() or "1"
    try:
        choice_num = int(src_choice)
    except ValueError:
        choice_num = 1

    if 1 <= choice_num <= len(examples):
        selected = examples[choice_num - 1]
        return backend, selected.read_text(encoding="utf-8"), [], selected.stem

    if choice_num == image_idx:
        raw_path = input("Image file path: ").strip().strip('"').strip("'")
        img_path = Path(raw_path)
        note = input("Optional extra note/instructions (press Enter to skip): ").strip()
        return "agnostic", note, [img_path], img_path.stem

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
    return backend, problem_text, [], "custom"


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
        "--image",
        type=Path,
        action="append",
        default=[],
        help="Path to an image of the LP problem (repeatable; uses agnostic backend).",
    )
    parser.add_argument(
        "--note",
        type=str,
        default="",
        help="Optional extra text instructions alongside an image.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not save Markdown/JSON outputs.",
    )
    parser.add_argument(
        "--no-solve",
        action="store_true",
        help="Skip numerical solving with SciPy HiGHS.",
    )
    args = parser.parse_args()

    if args.file or args.image:
        backend = args.backend or "agnostic"
        problem_text = args.file.read_text(encoding="utf-8") if args.file else ""
        if args.note:
            problem_text = f"{problem_text}\n\n{args.note}".strip()
        image_paths = args.image
        stem = args.file.stem if args.file else image_paths[0].stem
    else:
        backend, problem_text, image_paths, stem = _interactive_menu()

    print("\nRunning LP modeling agent...\n")
    result = _run_agent(
        backend,
        problem_text,
        image_paths=image_paths,
        solve=not args.no_solve,
        verbose=True,
    )

    print("\n" + "=" * 60)
    print(result.markdown)
    print("=" * 60)
    solver_info = ""
    if result.solution is not None:
        z_str = (
            f" Z*={result.solution.objective_value:g}"
            if result.solution.objective_value is not None
            else ""
        )
        solver_info = f" | solver={result.solution.status}{z_str}"
    print(
        f"Done | provider={result.provider} | model={result.model_name} | "
        f"iterations={result.iterations} | valid={result.validation.is_valid}{solver_info}"
    )

    if not args.no_save:
        md_path, json_path = _save_outputs(backend, result, stem)
        print(f"Saved Markdown -> {md_path}")
        print(f"Saved JSON     -> {json_path}")


if __name__ == "__main__":
    main()
