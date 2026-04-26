"""
Tree of Thoughts BFS solver for the Game of 24.

This implementation follows the Game of 24 setup from the ToT paper:
- thoughts are 3 intermediate equations;
- each node uses an LLM propose prompt to generate next steps;
- each candidate state is evaluated with an LLM value prompt;
- BFS keeps the top b states after each depth, with b=5 by default.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any, Dict, List, Optional

from llm_clients import LLMClient
from solver_classic import Number, _combine
from tot_prompts import (
    ProposedStep,
    build_propose_prompt,
    build_value_prompt,
    parse_propose_output,
    parse_value_output,
    value_to_score,
)


GOAL = Fraction(24)
State = Dict[str, Any]


class ToTSolver:
    """BFS Tree-of-Thoughts solver with LLM generation and evaluation."""

    def __init__(
        self,
        llm: LLMClient,
        breadth_limit: int = 5,
        n_evaluate: int = 3,
        prune_impossible: bool = False,
        verbose: bool = False,
    ) -> None:
        self.llm = llm
        self.breadth_limit = breadth_limit
        self.n_evaluate = n_evaluate
        self.prune_impossible = prune_impossible
        self.verbose = verbose
        self.llm_calls = 0
        self._propose_cache: Dict[tuple[Fraction, ...], str] = {}
        self._value_cache: Dict[tuple[Fraction, ...], List[str]] = {}

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    @staticmethod
    def _remaining_values(state: State) -> List[Fraction]:
        return [item[0] for item in state["items"]]

    @staticmethod
    def _find_item_index(items: List[Number], value: Fraction) -> Optional[int]:
        for idx, item in enumerate(items):
            if item[0] == value:
                return idx
        return None

    def _apply_step_to_state(self, state: State, step: ProposedStep) -> Optional[State]:
        items = list(state["items"])
        i = self._find_item_index(items, step.a)
        if i is None:
            return None
        a_item = items.pop(i)

        j = self._find_item_index(items, step.b)
        if j is None:
            return None
        b_item = items.pop(j)

        combined = _combine(a_item, b_item, step.op)
        if combined is None:
            return None

        return {
            "items": items + [combined],
            "history": state["history"] + [step.step_line],
            "score": 1.0,
            "value_votes": {},
        }

    def _propose(self, state: State) -> List[State]:
        values = self._remaining_values(state)
        cache_key = tuple(sorted(values))
        if cache_key in self._propose_cache:
            raw = self._propose_cache[cache_key]
        else:
            prompt = build_propose_prompt(values)
            raw = self.llm.complete(prompt)
            self.llm_calls += 1
            self._propose_cache[cache_key] = raw

        children: List[State] = []
        for step in parse_propose_output(raw, values):
            child = self._apply_step_to_state(state, step)
            if child is not None:
                children.append(child)

        if self.verbose and not children:
            self._log(f"    propose parsed 0 valid steps from: {raw[:160]!r}")
        return children

    def _evaluate(self, state: State) -> float:
        values = self._remaining_values(state)
        if len(values) == 1:
            return 20.0 if values[0] == GOAL else 0.001

        cache_key = tuple(sorted(values))
        votes = {"sure": 0, "maybe": 0, "impossible": 0}
        score = 0.0
        cached_labels = self._value_cache.get(cache_key, [])
        while len(cached_labels) < self.n_evaluate:
            prompt = build_value_prompt(values)
            raw = self.llm.complete(prompt)
            self.llm_calls += 1
            cached_labels.append(parse_value_output(raw))
        self._value_cache[cache_key] = cached_labels

        for label in cached_labels[: self.n_evaluate]:
            votes[label] += 1
            score += value_to_score(label)

        state["value_votes"] = votes
        return score

    @staticmethod
    def _goal_result(state: State, nodes_visited: int, nodes_pruned: int, llm_calls: int) -> Dict[str, Any]:
        expr = state["items"][0][1]
        return {
            "success": True,
            "solution": f"{expr} = 24",
            "nodes_visited": nodes_visited,
            "nodes_pruned": nodes_pruned,
            "llm_calls": llm_calls,
            "steps": state["history"],
        }

    def solve(self, initial_nums: List[int]) -> Dict[str, Any]:
        """Run ToT-BFS and return a structured result dictionary."""
        self.llm_calls = 0
        initial: State = {
            "items": [(Fraction(n), str(n), None) for n in initial_nums],
            "history": [],
            "score": 1.0,
            "value_votes": {},
        }
        frontier: List[State] = [initial]
        nodes_visited = 0
        nodes_pruned = 0

        for depth in range(3):
            self._log(f"\n  depth {depth + 1}/3 frontier={len(frontier)}")
            candidates: List[State] = []

            for state in frontier:
                children = self._propose(state)
                nodes_visited += len(children)
                self._log(
                    "    propose "
                    f"{[str(v) for v in self._remaining_values(state)]} -> {len(children)}"
                )

                for child in children:
                    if len(child["items"]) == 1 and child["items"][0][0] == GOAL:
                        return self._goal_result(child, nodes_visited, nodes_pruned, self.llm_calls)
                    child["score"] = self._evaluate(child)
                candidates.extend(children)

            before_prune = len(candidates)
            if self.prune_impossible:
                candidates = [
                    c for c in candidates
                    if c.get("value_votes", {}).get("impossible", 0) < self.n_evaluate
                ]
            nodes_pruned += before_prune - len(candidates)

            if not candidates:
                break

            candidates.sort(key=lambda c: c["score"], reverse=True)
            frontier = candidates[: self.breadth_limit]
            if self.verbose:
                preview = []
                for c in frontier:
                    last = c["history"][-1] if c["history"] else ""
                    preview.append(f"{last} score={c['score']}")
                self._log("    kept: " + " | ".join(preview))

        best = frontier[0] if frontier else initial
        return {
            "success": False,
            "solution": None,
            "nodes_visited": nodes_visited,
            "nodes_pruned": nodes_pruned,
            "llm_calls": self.llm_calls,
            "steps": best["history"],
        }
