"""Automated Execution / Optimal-Value Accuracy benchmark for OR Agent.

Pipeline per problem:
  1. Load (question, ground_truth_answer) from `.jsonl` dataset.
  2. Optionally skip already-tested problem indices (`--skip-tested`) or retry failed ones (`--retry-failed`).
  3. Run `AgnosticLPAgent` with solver-in-the-loop (`core/solver.py`, SciPy HiGHS).
  4. Compare predicted optimal objective Z*_pred vs ground truth Z*_true.
  5. Save incremental progress to `benchmark/results/progress_<dataset>.json` after every problem
     so interrupted runs never repeat completed tests.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agnostic_agent import AgnosticLPAgent
from benchmark.download_datasets import DATASET_FILES, download_dataset
from core.solver import solve_lp_model

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _progress_path(dataset: str) -> Path:
    return RESULTS_DIR / f"progress_{dataset}.json"


def _load_progress(dataset: str) -> dict[str, dict[str, Any]]:
    path = _progress_path(dataset)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data.get("items", {})
    return {str(k): v for k, v in items.items()}


def _save_progress(
    dataset: str, total_in_dataset: int, items: dict[str, dict[str, Any]]
) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tested_count = len(items)
    solved_count = sum(1 for r in items.values() if str(r.get("status", "")).lower() == "optimal")
    matched_count = sum(1 for r in items.values() if r.get("matched"))
    payload = {
        "dataset": dataset,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "total_in_dataset": total_in_dataset,
        "tested_count": tested_count,
        "remaining_count": max(0, total_in_dataset - tested_count),
        "solved_count": solved_count,
        "matched_count": matched_count,
        "cumulative_accuracy_pct": round(
            (matched_count / tested_count * 100.0) if tested_count else 0.0, 2
        ),
        "items": items,
    }
    path = _progress_path(dataset)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _print_progress_summary(
    dataset: str, total_in_dataset: int, items: dict[str, dict[str, Any]]
) -> None:
    tested = len(items)
    remaining = max(0, total_in_dataset - tested)
    solved = sum(1 for r in items.values() if str(r.get("status", "")).lower() == "optimal")
    matched = sum(1 for r in items.values() if r.get("matched"))
    failed = tested - matched
    acc = (matched / tested * 100.0) if tested else 0.0
    print(f"=== Cumulative Progress: {dataset} ===")
    print(f"  Total problems : {total_in_dataset}")
    print(f"  Tested         : {tested}")
    print(f"  Remaining      : {remaining}")
    print(f"  Solved         : {solved}/{tested}" if tested else "  Solved         : 0/0")
    print(
        f"  Matched (Acc)  : {matched}/{tested} ({acc:.1f}%)"
        if tested
        else "  Matched (Acc)  : 0/0 (0.0%)"
    )
    print(f"  Failed/Mismatch: {failed}")
    print(f"  Tracker file   : {_progress_path(dataset)}")


def _is_match(pred: float | None, gt: float, rel_tol: float) -> tuple[bool, float | None]:
    if pred is None:
        return False, None
    denom = max(1.0, abs(gt))
    rel_err = abs(pred - gt) / denom
    return rel_err <= rel_tol, rel_err


def _load_all_rows(dataset_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with dataset_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _select_samples(
    all_rows: list[dict[str, Any]],
    items: dict[str, dict[str, Any]],
    *,
    offset: int,
    limit: int | None,
    skip_tested: bool,
    retry_failed: bool,
) -> list[dict[str, Any]]:
    candidates = all_rows[offset:]
    if retry_failed:
        candidates = [
            row
            for pos, row in enumerate(candidates, start=offset)
            if (key := str(row.get("index", pos))) in items and not items[key].get("matched")
        ]
    elif skip_tested:
        candidates = [
            row
            for pos, row in enumerate(candidates, start=offset)
            if str(row.get("index", pos)) not in items
        ]

    if limit is not None:
        candidates = candidates[:limit]
    return candidates


def run_benchmark(
    dataset: str,
    *,
    limit: int | None = 5,
    offset: int = 0,
    rel_tol: float = 1e-4,
    skip_tested: bool = False,
    retry_failed: bool = False,
    status_only: bool = False,
) -> dict[str, Any]:
    dataset_path = download_dataset(dataset)
    all_rows = _load_all_rows(dataset_path)
    total_in_dataset = len(all_rows)
    items = _load_progress(dataset)

    if status_only:
        _print_progress_summary(dataset, total_in_dataset, items)
        return {
            "dataset": dataset,
            "total_in_dataset": total_in_dataset,
            "tested": len(items),
            "remaining": max(0, total_in_dataset - len(items)),
        }

    samples = _select_samples(
        all_rows,
        items,
        offset=offset,
        limit=limit,
        skip_tested=skip_tested,
        retry_failed=retry_failed,
    )

    if not samples:
        print(f"[Benchmark] No problems selected for dataset='{dataset}'.")
        _print_progress_summary(dataset, total_in_dataset, items)
        return {
            "dataset": dataset,
            "total": 0,
            "solved": 0,
            "matched": 0,
            "records": [],
        }

    agent = AgnosticLPAgent()
    mode = "retry-failed" if retry_failed else ("skip-tested" if skip_tested else "slice")
    print(
        f"=== OR Agent Benchmark | dataset={dataset} | mode={mode} | "
        f"selected={len(samples)} (offset={offset}) | rel_tol={rel_tol} ==="
    )

    records: list[dict[str, Any]] = []
    solved_count = 0
    matched_count = 0

    for i, sample in enumerate(samples, start=1):
        idx = sample.get("index", offset + i - 1)
        idx_key = str(idx)
        question = str(sample["question"])
        gt_raw = sample["answer"]
        try:
            gt = float(gt_raw)
        except (TypeError, ValueError):
            gt = None

        t0 = time.time()
        record: dict[str, Any] = {
            "index": idx,
            "ground_truth": gt,
            "status": "AgentError",
            "predicted_objective": None,
            "lp_relaxation_objective": None,
            "matched": False,
            "matched_via_relaxation": False,
            "rel_error": None,
            "iterations": 0,
            "provider": None,
            "model": None,
            "elapsed_sec": 0.0,
            "error": None,
            "tested_at": datetime.now().isoformat(timespec="seconds"),
        }

        try:
            agent_res = agent.model_problem(question, solve=True, verbose=False)
            solve_res = agent_res.solution or solve_lp_model(agent_res.model)

            record["iterations"] = agent_res.iterations
            record["provider"] = agent_res.provider
            record["model"] = agent_res.model_name
            record["status"] = solve_res.status
            record["predicted_objective"] = solve_res.objective_value
            record["lp_relaxation_objective"] = solve_res.lp_relaxation_objective
            record["error"] = None if solve_res.status == "optimal" else solve_res.message
            record["variable_values"] = {v.symbol: v.value for v in solve_res.variables}

            if solve_res.status == "optimal" and solve_res.objective_value is not None:
                solved_count += 1
                if gt is not None:
                    matched, rel_err = _is_match(solve_res.objective_value, gt, rel_tol)
                    record["matched"] = matched
                    record["rel_error"] = rel_err
                    if matched:
                        matched_count += 1
                    elif solve_res.lp_relaxation_objective is not None:
                        rel_match, _ = _is_match(solve_res.lp_relaxation_objective, gt, rel_tol)
                        record["matched_via_relaxation"] = rel_match
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"

        record["elapsed_sec"] = round(time.time() - t0, 2)
        records.append(record)
        items[idx_key] = record
        _save_progress(dataset, total_in_dataset, items)

        tag = (
            "MATCH"
            if record["matched"]
            else ("RELAX-MAT" if record.get("matched_via_relaxation") else record["status"].upper())
        )
        pred_str = (
            f"{record['predicted_objective']:.4g}"
            if record["predicted_objective"] is not None
            else "None"
        )
        relax_note = (
            f" | lp_rel={record['lp_relaxation_objective']:.4g}"
            if record.get("lp_relaxation_objective") is not None
            and not record["matched"]
            else ""
        )
        print(
            f"[{i}/{len(samples)}] idx={idx} | {tag:<10} | "
            f"pred={pred_str:<10} | true={gt} | "
            f"iter={record['iterations']} | {record['elapsed_sec']}s{relax_note}"
            + (f" | err={record['error']}" if record["error"] else "")
        )

    total = len(samples)
    solve_rate = (solved_count / total * 100.0) if total else 0.0
    accuracy = (matched_count / total * 100.0) if total else 0.0

    summary = {
        "dataset": dataset,
        "mode": mode,
        "offset": offset,
        "total": total,
        "solved": solved_count,
        "matched": matched_count,
        "solve_rate_pct": round(solve_rate, 2),
        "optimal_accuracy_pct": round(accuracy, 2),
        "rel_tol": rel_tol,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "records": records,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"{dataset}_n{total}_{ts}.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 60)
    print(f"Batch Run        : {dataset} (n={total}, mode={mode})")
    print(f"Solve Rate       : {solved_count}/{total} ({solve_rate:.1f}%)")
    print(f"Optimal Accuracy : {matched_count}/{total} ({accuracy:.1f}%)")
    print(f"Saved Batch      : {out_path}")
    _print_progress_summary(dataset, total_in_dataset, items)
    print("=" * 60)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OR Agent Optimal-Value Benchmark")
    parser.add_argument(
        "--dataset",
        choices=list(DATASET_FILES.keys()),
        default="nl4opt",
        help="Benchmark dataset to evaluate (default: nl4opt).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of problems to evaluate (default: 5).",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Starting problem offset (default: 0).",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=1e-4,
        help="Relative tolerance for matching optimal objective value (default: 1e-4).",
    )
    parser.add_argument(
        "--skip-tested",
        action="store_true",
        help="Skip problem indices already recorded in progress_<dataset>.json.",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Re-run only problem indices previously recorded as non-matching/failed.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Print cumulative progress summary for the dataset and exit.",
    )
    args = parser.parse_args()
    run_benchmark(
        args.dataset,
        limit=args.limit,
        offset=args.offset,
        rel_tol=args.tol,
        skip_tested=args.skip_tested,
        retry_failed=args.retry_failed,
        status_only=args.status,
    )


if __name__ == "__main__":
    main()
