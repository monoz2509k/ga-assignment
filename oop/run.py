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

from oop.src.config import GAConfig
from oop.src.ga import GeneticAlgorithm
from oop.src.problems import build_knapsack, onemax_fitness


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

    config = GAConfig()
    rng_onemax = random.Random(config.seed)
    ga_onemax = GeneticAlgorithm(config=config, fitness_fn=onemax_fitness, rng=rng_onemax)
    onemax_result = ga_onemax.run()

    rng_knapsack = random.Random(config.seed)
    knapsack = build_knapsack(config.chromosome_length, rng_knapsack)
    ga_knapsack = GeneticAlgorithm(config=config, fitness_fn=knapsack.fitness, rng=rng_knapsack)
    knapsack_result = ga_knapsack.run()

    _plot_curve(onemax_result.fitness_history, "OOP GA - One Max Fitness Curve", reports_dir / "onemax_curve.png")
    _plot_curve(
        knapsack_result.fitness_history,
        "OOP GA - Knapsack Fitness Curve",
        reports_dir / "knapsack_curve.png",
    )

    output: Dict[str, object] = {
        "implementation": "oop",
        "seed": config.seed,
        "configuration": {
            "chromosome_length": config.chromosome_length,
            "population_size": config.population_size,
            "tournament_k": config.tournament_k,
            "crossover_probability": config.crossover_probability,
            "mutation_probability_per_bit": 1.0 / config.chromosome_length,
            "elitism_count": config.elitism_count,
            "generations": config.generations,
        },
        "onemax": onemax_result.to_dict(),
        "knapsack": {
            **knapsack_result.to_dict(),
            "capacity": knapsack.capacity,
            "item_count": len(knapsack.values),
        },
    }

    with (reports_dir / "results_oop.json").open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print("OOP One Max fitness history:", onemax_result.fitness_history)
    print("OOP One Max best fitness:", onemax_result.best_fitness)
    print("OOP One Max runtime (s):", round(onemax_result.runtime_seconds, 6))
    print("OOP Knapsack fitness history:", knapsack_result.fitness_history)
    print("OOP Knapsack best fitness:", knapsack_result.best_fitness)
    print("OOP Knapsack runtime (s):", round(knapsack_result.runtime_seconds, 6))


if __name__ == "__main__":
    main()
