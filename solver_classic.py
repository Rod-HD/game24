"""
Classic BFS and DFS solvers for the Game of 24.

State representation
--------------------
A *state* is a list of Numbers, where each Number is a 3-tuple:

    (value: Fraction, expr_str: str, top_op: Optional[str])

- ``value``   – the exact numeric value (Fraction avoids float rounding).
- ``expr_str``– the expression string that produces this value.
- ``top_op``  – the outermost operator used to build this expression,
                or None for a bare integer literal.

Tracking ``top_op`` lets us insert parentheses correctly when two
expressions are combined (see ``_needs_parens``).

Search
------
- **BFS** explores the full tree and collects *all* distinct solutions.
- **DFS** returns the *first* solution found (depth-first order).

Both return a node-count alongside their result for benchmarking.
"""

from collections import deque
from fractions import Fraction
from typing import List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

# Each "number" in a state tracks value, expression string, and outermost op.
Number = Tuple[Fraction, str, Optional[str]]
State = List[Number]

GOAL: Fraction = Fraction(24)
OPS: Tuple[str, ...] = ("+", "-", "*", "/")


# ---------------------------------------------------------------------------
# Expression-building helpers
# ---------------------------------------------------------------------------

def _needs_parens(num: Number, parent_op: str, is_right: bool) -> bool:
    """
    Decide whether ``num``'s expression string needs wrapping in parentheses.

    Parenthesisation rules (derived from Python's operator precedence and
    left-to-right associativity):

    - ``*`` parent: left or right operand needs parens only when its top op
      is ``+`` or ``-`` (lower precedence).
    - ``/`` parent, **left** operand: same as ``*`` — parens only for ``+``/``-``.
    - ``/`` parent, **right** operand: *always* needs parens when composite,
      because ``a/b*c != a/(b*c)`` and ``a/b/c != a/(b/c)``.
    - ``-`` parent, **right** operand: needs parens when top op is ``+`` or
      ``-`` to prevent ``a-(b+c)`` being misread as ``a-b+c``.
    - All other cases: no parens needed.

    Args:
        num: The number whose expression may need parentheses.
        parent_op: The operator that will combine ``num`` with another.
        is_right: True when ``num`` is the right-hand operand.

    Returns:
        True if the expression string should be wrapped in ``( )``.
    """
    _, _, top_op = num
    if top_op is None:
        return False  # bare integer literal — never needs parens

    if parent_op == "*":
        return top_op in ("+", "-")

    if parent_op == "/":
        if is_right:
            # Any composite right operand of division needs parens.
            return True
        # Left operand: only lower-precedence ops need parens.
        return top_op in ("+", "-")

    if parent_op == "-" and is_right:
        # "a - (b + c)" vs "a - b + c" — must parenthesise.
        return top_op in ("+", "-")

    return False  # "+" parent, or "-" with left operand — no parens needed


def _combine(a: Number, b: Number, op: str) -> Optional[Number]:
    """
    Combine two numbers with ``op`` and return the resulting Number.

    Builds the expression string respecting operator precedence so that
    no parentheses are added unless strictly necessary.

    Args:
        a: Left operand.
        b: Right operand.
        op: One of ``'+'``, ``'-'``, ``'*'``, ``'/'``.

    Returns:
        New Number, or ``None`` for division by zero.
    """
    a_val, a_str, _ = a
    b_val, b_str, _ = b

    if op == "/" and b_val == 0:
        return None

    if op == "+":
        new_val: Fraction = a_val + b_val
    elif op == "-":
        new_val = a_val - b_val
    elif op == "*":
        new_val = a_val * b_val
    else:
        new_val = a_val / b_val

    a_wrapped = f"({a_str})" if _needs_parens(a, op, False) else a_str
    b_wrapped = f"({b_str})" if _needs_parens(b, op, True) else b_str
    new_str = f"{a_wrapped}{op}{b_wrapped}"

    return (new_val, new_str, op)


# ---------------------------------------------------------------------------
# Public API — action enumeration
# ---------------------------------------------------------------------------

def get_all_actions(
    nums: List[Fraction],
) -> List[Tuple[Fraction, Fraction, str, Fraction, str]]:
    """
    Return every valid single-step action on a list of numeric values.

    An action picks two numbers *a* and *b* (at distinct indices) and applies
    one of the four basic operators.  Commutative operators (``+``, ``*``) are
    emitted only once per unordered pair to avoid redundancy.  Division by zero
    is excluded.

    Args:
        nums: Current list of Fraction values.

    Returns:
        List of ``(a, b, op, result, expr_str)`` tuples where

        - ``a``, ``b``    – the chosen operands (Fraction)
        - ``op``          – the operator string
        - ``result``      – computed Fraction result
        - ``expr_str``    – human-readable ``"a op b"`` string (values only,
                            no precedence-aware parenthesisation)
    """
    actions: List[Tuple[Fraction, Fraction, str, Fraction, str]] = []
    n = len(nums)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            a, b = nums[i], nums[j]
            for op in OPS:
                if op in ("+", "*") and i > j:
                    continue  # skip commutative duplicate
                if op == "/" and b == 0:
                    continue  # skip division by zero
                if op == "+":
                    result: Fraction = a + b
                elif op == "-":
                    result = a - b
                elif op == "*":
                    result = a * b
                else:
                    result = a / b
                a_s = str(int(a)) if a.denominator == 1 else str(a)
                b_s = str(int(b)) if b.denominator == 1 else str(b)
                actions.append((a, b, op, result, f"{a_s}{op}{b_s}"))
    return actions


# ---------------------------------------------------------------------------
# Internal state-transition helper
# ---------------------------------------------------------------------------

def _get_next_states(state: State) -> List[State]:
    """
    Generate all valid successor states by combining any two numbers.

    For commutative operators (``+``, ``*``) only one ordering of each pair
    is produced.  Successor states have one fewer element than ``state``.

    Args:
        state: Current list of Numbers.

    Returns:
        List of new States (each with ``len(state) - 1`` elements).
    """
    next_states: List[State] = []
    n = len(state)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            for op in OPS:
                if op in ("+", "*") and i > j:
                    continue  # commutative: skip reverse ordering
                combined = _combine(state[i], state[j], op)
                if combined is None:
                    continue
                remaining = [state[k] for k in range(n) if k != i and k != j]
                next_states.append(remaining + [combined])
    return next_states


# ---------------------------------------------------------------------------
# Public API — solvers
# ---------------------------------------------------------------------------

def solve_bfs(nums: List[int]) -> Tuple[List[str], int]:
    """
    Find **all** Game of 24 solutions using Breadth-First Search.

    Explores the complete state tree.  Duplicate expression strings are
    deduplicated via a set before returning.

    Args:
        nums: List of 4 integers (the starting numbers).

    Returns:
        ``(solutions, nodes_explored)`` where

        - ``solutions``      – sorted list of unique solution expression strings
          (empty list when no solution exists).
        - ``nodes_explored`` – total number of states dequeued.
    """
    initial: State = [(Fraction(n), str(n), None) for n in nums]
    queue: deque[State] = deque([initial])
    solutions: Set[str] = set()
    nodes = 0

    while queue:
        state = queue.popleft()
        nodes += 1

        if len(state) == 1:
            val, expr, _ = state[0]
            if val == GOAL:
                solutions.add(expr)
            continue  # no further expansion from a single-number state

        for next_state in _get_next_states(state):
            queue.append(next_state)

    return sorted(solutions), nodes


def solve_dfs(nums: List[int]) -> Tuple[Optional[str], int]:
    """
    Find the **first** Game of 24 solution using Depth-First Search.

    Backtracks as soon as a solution is found; does not explore the full tree.

    Args:
        nums: List of 4 integers (the starting numbers).

    Returns:
        ``(solution, nodes_explored)`` where

        - ``solution``       – expression string of the first solution found,
          or ``None`` when no solution exists.
        - ``nodes_explored`` – total recursive calls made.
    """
    nodes = 0

    def _dfs(state: State) -> Optional[str]:
        nonlocal nodes
        nodes += 1

        if len(state) == 1:
            val, expr, _ = state[0]
            return expr if val == GOAL else None

        for next_state in _get_next_states(state):
            result = _dfs(next_state)
            if result is not None:
                return result  # early exit on first solution

        return None

    initial: State = [(Fraction(n), str(n), None) for n in nums]
    solution = _dfs(initial)
    return solution, nodes


# ---------------------------------------------------------------------------
# Public API — verification
# ---------------------------------------------------------------------------

def verify_solution(expr_str: str, original_nums: List[int]) -> bool:
    """
    Verify that a candidate expression is a valid Game of 24 solution.

    Delegates to :func:`utils.verify_solution` which checks both that the
    correct numbers are used and that the expression evaluates to 24.

    Args:
        expr_str: Candidate expression string (e.g. ``"(13-9)*(10-4)"``).
        original_nums: The four original integers.

    Returns:
        ``True`` if and only if the expression is valid.
    """
    from utils import verify_solution as _verify
    return _verify(expr_str, original_nums)
