"""
Benchmark runner for the Game of 24 Classic Solver.

Runs BFS and DFS on 11 hand-verified test cases, measures time and node
counts, verifies every found solution, and prints a summary table.
"""

import time
from typing import Any, Dict, List

from solver_classic import solve_bfs, solve_dfs
from utils import format_results_table, verify_solution

# ---------------------------------------------------------------------------
# Test cases (numbers + at least one known-valid solution each)
# ---------------------------------------------------------------------------

TEST_CASES: List[Dict[str, Any]] = [
    {"nums": [8, 13, 6, 9],  "ref": ["13+9+8-6", "(9+8-13)*6"]},
    {"nums": [10, 11, 4, 8], "ref": ["(10+4-11)*8"]},
    {"nums": [6, 10, 7, 6],  "ref": ["(10-7)*6+6"]},
    {"nums": [7, 5, 8, 8],   "ref": ["(7-5)*8+8", "(8+7)*8/5"]},
    {"nums": [13, 12, 5, 2], "ref": ["12/2+13+5", "(13+5)*2-12"]},
    {"nums": [8, 12, 8, 10], "ref": ["(12-10)*8+8"]},
    {"nums": [7, 13, 8, 8],  "ref": ["(13+8)*8/7"]},
    {"nums": [9, 3, 13, 4],  "ref": ["(13+4-9)*3"]},
    {"nums": [7, 13, 13, 1], "ref": ["(13*13-1)/7"]},
    {"nums": [5, 10, 10, 7], "ref": ["10*7/5+10"]},
    {"nums": [3, 3, 9, 3],   "ref": ["(9-3/3)*3"]},
]


# ---------------------------------------------------------------------------
# Benchmark logic
# ---------------------------------------------------------------------------

def _run_case(nums: List[int]) -> Dict[str, Any]:
    """Run BFS and DFS on *nums* and return timing + solution data."""
    t0 = time.perf_counter()
    bfs_solutions, bfs_nodes = solve_bfs(nums)
    bfs_time = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    dfs_solution, dfs_nodes = solve_dfs(nums)
    dfs_time = (time.perf_counter() - t0) * 1000

    bfs_valid = bool(bfs_solutions) and all(
        verify_solution(s, nums) for s in bfs_solutions
    )
    dfs_valid = dfs_solution is not None and verify_solution(dfs_solution, nums)

    return {
        "bfs_solutions": bfs_solutions,
        "dfs_solution": dfs_solution,
        "bfs_time_ms": bfs_time,
        "dfs_time_ms": dfs_time,
        "bfs_nodes": bfs_nodes,
        "dfs_nodes": dfs_nodes,
        "bfs_valid": bfs_valid,
        "dfs_valid": dfs_valid,
    }


def _check_ref_solutions(nums: List[int], ref: List[str]) -> str:
    """
    Verify every reference solution in *ref* against *nums*.

    Returns a short status string like ``"2/2 ref OK"`` or
    ``"FAIL: (bad expr)"`` for the first failing reference solution.
    """
    for expr in ref:
        if not verify_solution(expr, nums):
            return f"FAIL: {expr}"
    return f"{len(ref)}/{len(ref)} ref OK"


def run_benchmark() -> None:
    """Execute the full benchmark and print results to stdout."""
    sep = "=" * 72
    print(sep)
    print("  Game of 24 — Classic Solver Benchmark")
    print(sep)

    results: List[Dict[str, Any]] = []
    bfs_solved = 0
    dfs_solved = 0
    ref_ok_all = True

    for i, case in enumerate(TEST_CASES, start=1):
        nums = case["nums"]
        ref = case["ref"]

        data = _run_case(nums)
        ref_status = _check_ref_solutions(nums, ref)
        if "FAIL" in ref_status:
            ref_ok_all = False

        results.append({"case": i, "nums": nums, "ref_status": ref_status, **data})

        if data["bfs_valid"]:
            bfs_solved += 1
        if data["dfs_valid"]:
            dfs_solved += 1

    # -----------------------------------------------------------------------
    # Main table
    # -----------------------------------------------------------------------
    print()
    print(format_results_table(results))

    # -----------------------------------------------------------------------
    # Reference-solution cross-check
    # -----------------------------------------------------------------------
    print()
    print(sep)
    print("  Reference solution verification")
    print(sep)
    for r in results:
        status_icon = "OK  " if "FAIL" not in r["ref_status"] else "FAIL"
        nums_str = str(r["nums"])
        print(f"  Case {r['case']:2d}  {nums_str:<20}  {status_icon}  {r['ref_status']}")

    # -----------------------------------------------------------------------
    # Summary line
    # -----------------------------------------------------------------------
    total = len(TEST_CASES)
    print()
    print(sep)
    ref_msg = "all ref solutions verified" if ref_ok_all else "SOME REF SOLUTIONS FAILED"
    print(
        f"  Summary: BFS solved {bfs_solved}/{total} | "
        f"DFS solved {dfs_solved}/{total} | "
        f"{ref_msg}"
    )
    print(sep)


if __name__ == "__main__":
    run_benchmark()
