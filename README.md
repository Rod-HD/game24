# Game of 24: Classic Search and Tree of Thoughts

This project implements the Game of 24 assignment using:

- classic exhaustive search with BFS/DFS;
- LLM input-output prompting;
- LLM chain-of-thought prompting;
- Tree of Thoughts BFS with local Ollama models.

The ToT setup follows the Game of 24 section of Yao et al., "Tree of Thoughts:
Deliberate Problem Solving with Large Language Models" (arXiv:2305.10601).
The public prompt examples are adapted from the authors' repository:
https://github.com/princeton-nlp/tree-of-thought-llm

## 1. Problem Modeling

State:

- A state is the multiset of remaining numbers.
- In the implementation, each number is stored as `(value, expression, top_operator)`.
- `Fraction` is used instead of float so arithmetic is exact.

Action:

- Pick two distinct remaining numbers `a` and `b`.
- Apply one of `+`, `-`, `*`, `/`.
- Division by zero is not allowed.
- For `+` and `*`, duplicate commutative actions are skipped in classic search.

Transition:

- Remove `a` and `b` from the state.
- Add the computed result as a new number.
- The state size decreases by 1.

Goal:

- The state has exactly one remaining number.
- That number is exactly `24`.
- The expression must use each original number exactly once.

## 2. Files

- `solver_classic.py`: exhaustive BFS/DFS solver and action generation.
- `tot_prompts.py`: IO, CoT, propose, and value prompts plus robust parsers.
- `tot_solver.py`: ToT-BFS with breadth limit `b=5` and 3 equation steps.
- `llm_baselines.py`: IO and CoT prompting baselines.
- `llm_clients.py`: local Ollama client using the OpenAI-compatible endpoint.
- `benchmark.py`: classic BFS/DFS benchmark.
- `run_benchmark_tot.py`: full classic + IO + CoT + ToT benchmark.
- `results_llm.json`: latest full LLM benchmark results.

## 3. Environment

Use the project virtual environment only:

```powershell
cd "D:\Duy\Docs\School\CS106 - Trí tuệ nhân tạo\Assignments\BT3\Option1\game24"
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Optional PATH for this terminal session:

```powershell
$env:PATH = "D:\Duy\Docs\School\CS106 - Trí tuệ nhân tạo\Assignments\BT3\Option1\game24\.venv\Scripts;$env:PATH"
```

No global Python package installation is required. No extra machine-level tools were installed.

Local Ollama text models detected:

- `qwen2.5:1.5b`
- `qwen2.5:7b`

`nomic-embed-text` was also installed, but it is an embedding model and is not used for solving.

## 4. Run

Classic BFS/DFS:

```powershell
.\.venv\Scripts\python.exe benchmark.py
```

Full LLM benchmark with the two local Ollama models:

```powershell
.\.venv\Scripts\python.exe run_benchmark_tot.py --n-evaluate 1 --max-tokens 180 --output results_llm.json
```

Paper-style stronger voting can be run with 3 value samples per candidate, but it is slower:

```powershell
.\.venv\Scripts\python.exe run_benchmark_tot.py --n-evaluate 3 --max-tokens 180 --output results_llm_value3.json
```

## 5. Benchmark Cases

The benchmark uses 11 verified Game of 24 cases:

| Case | Numbers | One reference solution |
|---:|---|---|
| 1 | 8 13 6 9 | 13 + 9 + 8 - 6 |
| 2 | 10 11 4 8 | (10 + 4 - 11) * 8 |
| 3 | 6 10 7 6 | (10 - 7) * 6 + 6 |
| 4 | 7 5 8 8 | (7 - 5) * 8 + 8 |
| 5 | 13 12 5 2 | 12 / 2 + 13 + 5 |
| 6 | 8 12 8 10 | (12 - 10) * 8 + 8 |
| 7 | 7 13 8 8 | (13 + 8) * 8 / 7 |
| 8 | 9 3 13 4 | (13 + 4 - 9) * 3 |
| 9 | 7 13 13 1 | (13 * 13 - 1) / 7 |
| 10 | 5 10 10 7 | 10 * 7 / 5 + 10 |
| 11 | 3 3 9 3 | (9 - 3 / 3) * 3 |

## 6. Latest Results

Classic search:

| Method | Solved |
|---|---:|
| BFS exhaustive | 11/11 |
| DFS exhaustive | 11/11 |

LLM benchmark, local Ollama, `n_evaluate=1`, `max_tokens=180`:

| Model | IO | CoT | ToT-BFS | Avg ToT calls |
|---|---:|---:|---:|---:|
| qwen2.5:1.5b | 0/11 | 0/11 | 0/11 | 16.7 |
| qwen2.5:7b | 0/11 | 0/11 | 1/11 | 25.3 |

The successful ToT result was:

- Case 1, `8 13 6 9`: `13 - 6 + 8 + 9 = 24`

## 7. Notes for Analysis

- Classic BFS/DFS is the ground truth because it exhaustively searches valid arithmetic transitions.
- IO and CoT often fail because the model must commit to a full expression in one generation.
- ToT improves the larger local model by exploring and evaluating intermediate equation states.
- The 1.5B model did not benefit in the full run because its proposed steps and value judgments were too noisy.
- The 7B model solved 1 case with ToT while IO/CoT solved none, showing a small but measurable gain under the local free setup.
- Results can vary across runs because Ollama generation uses temperature `0.7`, matching the paper's sampling setup.
