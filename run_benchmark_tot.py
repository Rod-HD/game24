"""
Run Game of 24 benchmarks for classic search, IO, CoT, and ToT-BFS.

Defaults use the two local Ollama text-generation models detected for this
assignment: qwen2.5:1.5b and qwen2.5:7b.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

from benchmark import TEST_CASES
from llm_baselines import run_cot_prompt, run_io_prompt
from llm_clients import OllamaClient
from solver_classic import solve_bfs, solve_dfs
from tot_solver import ToTSolver
from utils import verify_solution


DEFAULT_MODELS = ["qwen2.5:1.5b", "qwen2.5:7b"]

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


def _fmt_nums(nums: List[int]) -> str:
    return " ".join(str(n) for n in nums)


def _run_classic(nums: List[int]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    bfs_solutions, bfs_nodes = solve_bfs(nums)
    bfs_elapsed = time.perf_counter() - t0

    t0 = time.perf_counter()
    dfs_solution, dfs_nodes = solve_dfs(nums)
    dfs_elapsed = time.perf_counter() - t0

    return {
        "bfs_success": bool(bfs_solutions),
        "bfs_solution": f"{bfs_solutions[0]} = 24" if bfs_solutions else None,
        "bfs_nodes": bfs_nodes,
        "bfs_elapsed_s": round(bfs_elapsed, 4),
        "dfs_success": dfs_solution is not None,
        "dfs_solution": f"{dfs_solution} = 24" if dfs_solution else None,
        "dfs_nodes": dfs_nodes,
        "dfs_elapsed_s": round(dfs_elapsed, 4),
    }


def _verify_tot_result(result: Dict[str, Any], nums: List[int]) -> bool:
    if not result.get("success") or not result.get("solution"):
        return False
    expr = result["solution"].split("=", 1)[0].strip()
    return verify_solution(expr, nums)


def _run_tot(solver: ToTSolver, nums: List[int]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    result = solver.solve(nums)
    elapsed_s = time.perf_counter() - t0
    ok = _verify_tot_result(result, nums)
    return {
        "method": "tot_bfs",
        "success": ok,
        "solution": result["solution"] if ok else None,
        "raw_success": result["success"],
        "steps": result["steps"],
        "nodes_visited": result["nodes_visited"],
        "nodes_pruned": result["nodes_pruned"],
        "llm_calls": result["llm_calls"],
        "elapsed_s": round(elapsed_s, 2),
    }


def run_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    cases = TEST_CASES[: args.limit] if args.limit else TEST_CASES
    models = args.models or DEFAULT_MODELS

    all_results: Dict[str, Any] = {
        "config": {
            "models": models,
            "n_cases": len(cases),
            "tot_breadth_limit": 5,
            "tot_steps": 3,
            "tot_n_evaluate": args.n_evaluate,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
        },
        "cases": [],
        "models": {},
    }

    print("=" * 88)
    print("Game of 24 benchmark: classic search vs IO, CoT, ToT-BFS")
    print("=" * 88)

    print("\nClassic search ground truth")
    for idx, case in enumerate(cases, start=1):
        nums = case["nums"]
        classic = _run_classic(nums)
        all_results["cases"].append({"case": idx, "nums": nums, "classic": classic})
        print(
            f"  case {idx:02d} {_fmt_nums(nums):<12} "
            f"BFS={'OK' if classic['bfs_success'] else 'FAIL'} "
            f"DFS={'OK' if classic['dfs_success'] else 'FAIL'}"
        )

    for model in models:
        print("\n" + "=" * 88)
        print(f"Model: {model}")
        print("=" * 88)
        llm = OllamaClient(
            model=model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        tot_solver = ToTSolver(
            llm=llm,
            breadth_limit=5,
            n_evaluate=args.n_evaluate,
            prune_impossible=False,
            verbose=args.verbose_tot,
        )
        model_results: List[Dict[str, Any]] = []

        for idx, case in enumerate(cases, start=1):
            nums = case["nums"]
            nums_label = _fmt_nums(nums)
            print(f"  case {idx:02d} {nums_label:<12} IO...", end="", flush=True)
            io_result = run_io_prompt(llm, nums)
            print("OK" if io_result["success"] else "FAIL", end=" | CoT...", flush=True)

            cot_result = run_cot_prompt(llm, nums)
            print("OK" if cot_result["success"] else "FAIL", end=" | ToT...", flush=True)

            tot_result = _run_tot(tot_solver, nums)
            print("OK" if tot_result["success"] else "FAIL")

            model_results.append({
                "case": idx,
                "nums": nums,
                "io": io_result,
                "cot": cot_result,
                "tot_bfs": tot_result,
            })

        all_results["models"][model] = model_results

    print("\n" + "=" * 88)
    print("Summary")
    print("=" * 88)
    header = f"{'Model':<16} {'IO':>8} {'CoT':>8} {'ToT-BFS':>8} {'Avg ToT calls':>14}"
    print(header)
    print("-" * len(header))
    for model, rows in all_results["models"].items():
        total = len(rows)
        io_ok = sum(1 for row in rows if row["io"]["success"])
        cot_ok = sum(1 for row in rows if row["cot"]["success"])
        tot_ok = sum(1 for row in rows if row["tot_bfs"]["success"])
        avg_calls = sum(row["tot_bfs"]["llm_calls"] for row in rows) / total if total else 0
        print(
            f"{model:<16} {io_ok}/{total:>6} {cot_ok}/{total:>6} "
            f"{tot_ok}/{total:>6} {avg_calls:>14.1f}"
        )

    output_path = os.path.join(os.path.dirname(__file__), args.output)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved results to: {output_path}")
    return all_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    parser.add_argument("--limit", type=int, default=0, help="Run only the first N cases.")
    parser.add_argument("--n-evaluate", type=int, default=1, help="Value calls per ToT candidate.")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--output", default="results_llm.json")
    parser.add_argument("--verbose-tot", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_benchmark(parse_args())
