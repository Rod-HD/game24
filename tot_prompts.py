"""
Prompt templates and parsers for Game of 24 LLM baselines and ToT.

The few-shot examples follow the public prompts released with Yao et al.,
"Tree of Thoughts: Deliberate Problem Solving with Large Language Models".
The parser is intentionally stricter than the model: Python verifies that every
proposed step uses available numbers and computes the result with Fraction math.
"""

from __future__ import annotations

import re
from fractions import Fraction
from typing import List, NamedTuple, Optional


class ProposedStep(NamedTuple):
    """A parsed one-step Game of 24 operation proposed by the LLM."""

    a: Fraction
    op: str
    b: Fraction
    result: Fraction
    new_remaining: List[Fraction]
    step_line: str


STANDARD_PROMPT = """Use numbers and basic arithmetic operations (+ - * /) to obtain 24.
Input: 4 4 6 8
Answer: (4 + 8) * (6 - 4) = 24
Input: 2 9 10 12
Answer: 2 * 12 * (10 - 9) = 24
Input: 4 9 10 13
Answer: (13 - 9) * (10 - 4) = 24
Input: 1 4 8 8
Answer: (8 / 4 + 1) * 8 = 24
Input: 5 5 5 9
Answer: 5 + 5 + 5 + 9 = 24
Input: {input}
Answer:"""


COT_PROMPT = """Use numbers and basic arithmetic operations (+ - * /) to obtain 24.
Each step, you are only allowed to choose two of the remaining numbers to obtain a new number.
Input: 4 4 6 8
Steps:
4 + 8 = 12 (left: 4 6 12)
6 - 4 = 2 (left: 2 12)
2 * 12 = 24 (left: 24)
Answer: (6 - 4) * (4 + 8) = 24
Input: 2 9 10 12
Steps:
12 * 2 = 24 (left: 9 10 24)
10 - 9 = 1 (left: 1 24)
24 * 1 = 24 (left: 24)
Answer: (12 * 2) * (10 - 9) = 24
Input: 4 9 10 13
Steps:
13 - 10 = 3 (left: 3 4 9)
9 - 3 = 6 (left: 4 6)
4 * 6 = 24 (left: 24)
Answer: 4 * (9 - (13 - 10)) = 24
Input: 1 4 8 8
Steps:
8 / 4 = 2 (left: 1 2 8)
1 + 2 = 3 (left: 3 8)
3 * 8 = 24 (left: 24)
Answer: (1 + 8 / 4) * 8 = 24
Input: 5 5 5 9
Steps:
5 + 5 = 10 (left: 5 9 10)
10 + 5 = 15 (left: 9 15)
15 + 9 = 24 (left: 24)
Answer: ((5 + 5) + 5) + 9 = 24
Input: {input}
Steps:"""


PROPOSE_PROMPT = """Input: 2 8 8 14
Possible next steps:
2 + 8 = 10 (left: 8 10 14)
8 / 2 = 4 (left: 4 8 14)
14 + 2 = 16 (left: 8 8 16)
2 * 8 = 16 (left: 8 14 16)
8 - 2 = 6 (left: 6 8 14)
14 - 8 = 6 (left: 2 6 8)
14 / 2 = 7 (left: 7 8 8)
14 - 2 = 12 (left: 8 8 12)
Input: {input}
Possible next steps:"""


VALUE_PROMPT = """Evaluate if given numbers can reach 24 (sure/maybe/impossible).
Use "maybe" when a path may exist but is not obvious.
10 14
10 + 14 = 24
sure
11 12
11 + 12 = 23
12 - 11 = 1
11 * 12 = 132
11 / 12 = 0.91
impossible
4 4 10
4 + 4 + 10 = 8 + 10 = 18
4 * 10 - 4 = 40 - 4 = 36
(10 - 4) * 4 = 6 * 4 = 24
sure
4 9 11
9 + 11 + 4 = 20 + 4 = 24
sure
5 7 8
5 + 7 + 8 = 12 + 8 = 20
(8 - 5) * 7 = 3 * 7 = 21
I cannot obtain 24 now, but numbers are within a reasonable range.
maybe
5 6 6
5 + 6 + 6 = 17
(6 - 5) * 6 = 1 * 6 = 6
I cannot obtain 24 now, but numbers are within a reasonable range.
maybe
10 10 11
10 + 10 + 11 = 31
(11 - 10) * 10 = 10
10 10 11 are all too big.
impossible
1 3 3
1 * 3 * 3 = 9
(1 + 3) * 3 = 12
1 3 3 are all too small.
impossible
{input}"""


_FRACTION_RE = r"-?\d+(?:\.\d+)?(?:/\d+)?"
_STEP_RE = re.compile(
    rf"(?P<a>{_FRACTION_RE})\s*(?P<op>[+\-*/xX×÷])\s*(?P<b>{_FRACTION_RE})"
)
_ANSWER_RE = re.compile(r"answer\s*:\s*(.+)", re.IGNORECASE)


def _fmt(n: Fraction) -> str:
    """Format a Fraction as an integer if possible, otherwise as a/b."""
    return str(int(n)) if n.denominator == 1 else f"{n.numerator}/{n.denominator}"


def _parse_number(raw: str) -> Fraction:
    """Parse a model-emitted integer, decimal, or simple fraction."""
    return Fraction(raw)


def _normalize_op(op: str) -> str:
    return {"x": "*", "X": "*", "×": "*", "÷": "/"}.get(op, op)


def _apply_op(a: Fraction, op: str, b: Fraction) -> Optional[Fraction]:
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/" and b != 0:
        return a / b
    return None


def parse_propose_output(text: str, remaining: List[Fraction]) -> List[ProposedStep]:
    """
    Parse paper-style propose output into validated next operations.

    Lines may be full steps, for example "13 - 9 = 4 (left: 4 6 8)", or
    shorter operation-only lines, for example "13 - 9". The returned result is
    always computed locally.
    """
    results: List[ProposedStep] = []
    seen: set[tuple[Fraction, str, Fraction]] = set()

    for line in text.splitlines():
        match = _STEP_RE.search(line)
        if not match:
            continue

        try:
            a = _parse_number(match.group("a"))
            op = _normalize_op(match.group("op"))
            b = _parse_number(match.group("b"))
        except (ValueError, ZeroDivisionError):
            continue

        pool = list(remaining)
        if a not in pool:
            continue
        pool.remove(a)
        if b not in pool:
            continue
        pool.remove(b)

        result = _apply_op(a, op, b)
        if result is None:
            continue

        key = (a, op, b)
        if key in seen:
            continue
        seen.add(key)

        new_remaining = pool + [result]
        left_str = " ".join(_fmt(n) for n in sorted(new_remaining, key=float))
        step_line = f"{_fmt(a)} {op} {_fmt(b)} = {_fmt(result)} (left: {left_str})"
        results.append(ProposedStep(a, op, b, result, new_remaining, step_line))

    return results


def parse_value_output(text: str) -> str:
    """Return one of sure, maybe, impossible from an LLM value response."""
    labels = re.findall(r"\b(sure|maybe|likely|impossible)\b", text.lower())
    if not labels:
        return "maybe"
    label = labels[-1]
    return "maybe" if label == "likely" else label


def value_to_score(label: str) -> float:
    """Paper-style heuristic values for selecting the top beam."""
    return {"sure": 20.0, "maybe": 1.0, "impossible": 0.001}.get(label, 1.0)


def build_standard_prompt(nums: List[int]) -> str:
    return STANDARD_PROMPT.format(input=" ".join(str(n) for n in nums))


def build_cot_prompt(nums: List[int]) -> str:
    return COT_PROMPT.format(input=" ".join(str(n) for n in nums))


def build_propose_prompt(remaining: List[Fraction]) -> str:
    nums_str = " ".join(_fmt(n) for n in remaining)
    return PROPOSE_PROMPT.format(input=nums_str)


def build_value_prompt(remaining: List[Fraction]) -> str:
    nums_str = " ".join(_fmt(n) for n in remaining)
    return VALUE_PROMPT.format(input=nums_str)


def extract_answer_expression(text: str) -> Optional[str]:
    """
    Extract a candidate final expression from IO or CoT model output.

    The verifier later checks that the expression uses the original numbers
    exactly once and evaluates to 24.
    """
    candidates: List[str] = []
    for line in text.splitlines():
        answer_match = _ANSWER_RE.search(line)
        if answer_match:
            candidates.append(answer_match.group(1))
        elif "= 24" in line or "=24" in line:
            candidates.append(line)

    if not candidates and text.strip():
        candidates.append(text.strip().splitlines()[-1])

    for candidate in reversed(candidates):
        candidate = candidate.strip().strip("`")
        candidate = candidate.replace("×", "*").replace("÷", "/")
        if "=" in candidate:
            candidate = candidate.split("=", 1)[0]
        candidate = candidate.replace("Answer:", "").replace("answer:", "").strip()
        candidate = candidate.rstrip(".")
        if re.search(r"\d", candidate):
            return candidate
    return None
