"""
Utility functions for the Game of 24 solver.

Provides safe expression evaluation using exact Fraction arithmetic,
solution verification, and benchmark result formatting.
"""

import re
from fractions import Fraction
from typing import Any, Dict, List, Optional


def eval_expr(expr_str: str) -> Optional[Fraction]:
    """
    Safely evaluate a mathematical expression string using exact Fraction arithmetic.

    Replaces integer literals with Fraction() calls before evaluating,
    so results are always exact rationals with no floating-point error.

    Args:
        expr_str: Expression string containing digits, +, -, *, /, (, ).

    Returns:
        Exact Fraction result, or None if evaluation fails.
    """
    try:
        # Wrap every integer literal in Fraction() for exact arithmetic
        safe = re.sub(r"\b(\d+)\b", r"Fraction(\1)", expr_str)
        return Fraction(eval(safe, {"Fraction": Fraction, "__builtins__": {}}))
    except Exception:
        return None


def extract_numbers(expr_str: str) -> List[int]:
    """
    Extract all integer literals from an expression string.

    Args:
        expr_str: A mathematical expression string.

    Returns:
        List of integers found in the expression (in order of appearance).
    """
    return [int(m) for m in re.findall(r"\d+", expr_str)]


def verify_solution(expr_str: str, original_nums: List[int]) -> bool:
    """
    Verify that an expression is a valid Game of 24 solution.

    Checks two conditions:
    1. The expression uses each of the original numbers exactly once.
    2. The expression evaluates to exactly 24.

    Args:
        expr_str: Candidate solution expression string.
        original_nums: The four original integers that must be used.

    Returns:
        True if and only if the expression is a valid solution.
    """
    if sorted(extract_numbers(expr_str)) != sorted(original_nums):
        return False
    return eval_expr(expr_str) == Fraction(24)


def format_results_table(results: List[Dict[str, Any]]) -> str:
    """
    Format benchmark results as a human-readable table string.

    Args:
        results: List of result dicts, each with keys:
            case (int), nums (List[int]), bfs_solutions (List[str]),
            dfs_solution (Optional[str]), bfs_time_ms (float),
            dfs_time_ms (float), bfs_nodes (int), dfs_nodes (int),
            bfs_valid (bool), dfs_valid (bool).

    Returns:
        Formatted table string (requires 'tabulate' to be installed).
    """
    try:
        from tabulate import tabulate
    except ImportError:
        return "tabulate not installed. Run: pip install tabulate"

    rows = []
    for r in results:
        nums_str = " ".join(str(n) for n in r["nums"])

        sols = r["bfs_solutions"]
        if len(sols) == 0:
            bfs_display = "NO SOLUTION"
        elif len(sols) <= 2:
            bfs_display = ", ".join(sols)
        else:
            bfs_display = ", ".join(sols[:2]) + f"  (+{len(sols) - 2} more)"

        dfs_display = r["dfs_solution"] if r["dfs_solution"] else "NO SOLUTION"

        bfs_ok = "OK" if r["bfs_valid"] else "FAIL"
        dfs_ok = "OK" if r["dfs_valid"] else "FAIL"

        rows.append([
            r["case"],
            nums_str,
            f"{len(r['bfs_solutions'])} {bfs_ok}",
            bfs_display,
            f"{dfs_display} {dfs_ok}",
            f"{r['bfs_time_ms']:.2f}",
            f"{r['dfs_time_ms']:.2f}",
            r["bfs_nodes"],
            r["dfs_nodes"],
        ])

    headers = [
        "Case", "Numbers",
        "#BFS", "BFS Solutions (first 2)",
        "DFS Solution",
        "BFS ms", "DFS ms",
        "BFS Nodes", "DFS Nodes",
    ]
    return tabulate(rows, headers=headers, tablefmt="grid")
