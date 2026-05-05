from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fp.src.ga_fp import knapsack_fitness_factory, make_knapsack, onemax_fitness, run_ga


def _plot_curve(history: list[float], title: str, output_path: Path) -> None:
    plt.figure(figsize=(8, 4.5))
    plt.plot(range(1, len(history) + 1), history, linewidth=1.5)
    plt.title(title)
    plt.xlabel("Generation")
    plt.ylabel("Best Fitness")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main() -> None:
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "chromosome_length": 100,
        "population_size": 100,
        "tournament_k": 3,
        "crossover_probability": 0.9,
        "elitism_count": 2,
        "generations": 300,
        "seed": 42,
    }

    onemax_result = run_ga(fitness_fn=onemax_fitness, **config)

    rng = random.Random(config["seed"])
    knapsack = make_knapsack(config["chromosome_length"], rng)
    knapsack_fitness = knapsack_fitness_factory(
        values=knapsack["values"],
        weights=knapsack["weights"],
        capacity=knapsack["capacity"],
    )
    knapsack_result = run_ga(fitness_fn=knapsack_fitness, **config)

    _plot_curve(onemax_result["fitness_history"], "FP GA - One Max Fitness Curve", reports_dir / "onemax_curve.png")
    _plot_curve(knapsack_result["fitness_history"], "FP GA - Knapsack Fitness Curve", reports_dir / "knapsack_curve.png")

    output: Dict[str, object] = {
        "implementation": "fp",
        "seed": config["seed"],
        "configuration": {
            **config,
            "mutation_probability_per_bit": 1.0 / config["chromosome_length"],
        },
        "onemax": onemax_result,
        "knapsack": {
            **knapsack_result,
            "capacity": knapsack["capacity"],
            "item_count": len(knapsack["values"]),
        },
    }

    with (reports_dir / "results_fp.json").open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print("FP One Max fitness history:", onemax_result["fitness_history"])
    print("FP One Max best fitness:", onemax_result["best_fitness"])
    print("FP One Max runtime (s):", round(onemax_result["runtime_seconds"], 6))
    print("FP Knapsack fitness history:", knapsack_result["fitness_history"])
    print("FP Knapsack best fitness:", knapsack_result["best_fitness"])
    print("FP Knapsack runtime (s):", round(knapsack_result["runtime_seconds"], 6))


if __name__ == "__main__":
    main()
