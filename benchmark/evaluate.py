"""Automated Execution / Optimal-Value Accuracy benchmark for OR Agent.

Pipeline per problem:
  1. Load (question, ground_truth_answer) from `.jsonl` dataset.
  2. Run `AgnosticLPAgent` with solver-in-the-loop (`core/solver.py`, SciPy HiGHS).
  3. Compare predicted optimal objective Z*_pred vs ground truth Z*_true.
  4. Print summary metrics and save detailed report to `benchmark/results/`.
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


def _is_match(pred: float | None, gt: float, rel_tol: float) -> tuple[bool, float | None]:
    if pred is None:
        return False, None
    denom = max(1.0, abs(gt))
    rel_err = abs(pred - gt) / denom
    return rel_err <= rel_tol, rel_err


def _load_samples(dataset_path: Path, offset: int, limit: int | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with dataset_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    sliced = rows[offset:]
    if limit is not None:
        sliced = sliced[:limit]
    return sliced


def run_benchmark(
    dataset: str,
    *,
    limit: int | None = 5,
    offset: int = 0,
    rel_tol: float = 1e-4,
) -> dict[str, Any]:
    dataset_path = download_dataset(dataset)
    samples = _load_samples(dataset_path, offset=offset, limit=limit)
    agent = AgnosticLPAgent()

    print(
        f"=== OR Agent Benchmark | dataset={dataset} | samples={len(samples)} "
        f"(offset={offset}) | rel_tol={rel_tol} ==="
    )

    records: list[dict[str, Any]] = []
    solved_count = 0
    matched_count = 0

    for i, sample in enumerate(samples, start=1):
        idx = sample.get("index", offset + i - 1)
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
            "matched": False,
            "rel_error": None,
            "iterations": 0,
            "provider": None,
            "model": None,
            "elapsed_sec": 0.0,
            "error": None,
        }

        try:
            agent_res = agent.model_problem(question, solve=True, verbose=False)
            solve_res = agent_res.solution or solve_lp_model(agent_res.model)

            record["iterations"] = agent_res.iterations
            record["provider"] = agent_res.provider
            record["model"] = agent_res.model_name
            record["status"] = solve_res.status
            record["predicted_objective"] = solve_res.objective_value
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
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"

        record["elapsed_sec"] = round(time.time() - t0, 2)
        records.append(record)

        tag = "MATCH" if record["matched"] else (record["status"].upper())
        pred_str = (
            f"{record['predicted_objective']:.4g}"
            if record["predicted_objective"] is not None
            else "None"
        )
        print(
            f"[{i}/{len(samples)}] idx={idx} | {tag:<10} | "
            f"pred={pred_str:<10} | true={gt} | "
            f"iter={record['iterations']} | {record['elapsed_sec']}s"
            + (f" | err={record['error']}" if record["error"] else "")
        )

    total = len(samples)
    solve_rate = (solved_count / total * 100.0) if total else 0.0
    accuracy = (matched_count / total * 100.0) if total else 0.0

    summary = {
        "dataset": dataset,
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
    print(f"Dataset          : {dataset} (n={total})")
    print(f"Solve Rate       : {solved_count}/{total} ({solve_rate:.1f}%)")
    print(f"Optimal Accuracy : {matched_count}/{total} ({accuracy:.1f}%)")
    print(f"Saved Report     : {out_path}")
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
    args = parser.parse_args()
    run_benchmark(args.dataset, limit=args.limit, offset=args.offset, rel_tol=args.tol)


if __name__ == "__main__":
    main()
