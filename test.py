from dotenv import load_dotenv; load_dotenv()
from llm_clients import OllamaClient, CerebrasClient
from tot_solver import ToTSolver

for name, client in [('ollama', OllamaClient()), ('cerebras', CerebrasClient())]:
    solver = ToTSolver(client, prune_impossible=False)
    result = solver.solve([8, 13, 6, 9])
    print(f'{name}: success={result["success"]}, solution={result["solution"]}, nodes={result["nodes_visited"]}')