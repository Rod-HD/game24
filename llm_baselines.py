"""IO and CoT prompting baselines for Game of 24."""

from __future__ import annotations

import time
from typing import Any, Dict, List

from llm_clients import LLMClient
from tot_prompts import build_cot_prompt, build_standard_prompt, extract_answer_expression
from utils import verify_solution


def run_io_prompt(llm: LLMClient, nums: List[int]) -> Dict[str, Any]:
    """Run one input-output prompting trial."""
    prompt = build_standard_prompt(nums)
    t0 = time.perf_counter()
    raw = llm.complete(prompt)
    elapsed_s = time.perf_counter() - t0
    expr = extract_answer_expression(raw)
    success = expr is not None and verify_solution(expr, nums)
    return {
        "method": "io",
        "success": success,
        "solution": f"{expr} = 24" if success else None,
        "candidate": expr,
        "raw": raw,
        "elapsed_s": round(elapsed_s, 2),
        "llm_calls": 1,
    }


def run_cot_prompt(llm: LLMClient, nums: List[int]) -> Dict[str, Any]:
    """Run one chain-of-thought prompting trial."""
    prompt = build_cot_prompt(nums)
    t0 = time.perf_counter()
    raw = llm.complete(prompt)
    elapsed_s = time.perf_counter() - t0
    expr = extract_answer_expression(raw)
    success = expr is not None and verify_solution(expr, nums)
    return {
        "method": "cot",
        "success": success,
        "solution": f"{expr} = 24" if success else None,
        "candidate": expr,
        "raw": raw,
        "elapsed_s": round(elapsed_s, 2),
        "llm_calls": 1,
    }
