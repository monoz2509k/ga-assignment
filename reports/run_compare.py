from __future__ import annotations

import json
import random
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import matplotlib.pyplot as plt

REPORTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = REPORTS_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fp.src.ga_fp import knapsack_fitness_factory, make_knapsack, onemax_fitness, run_ga
from oop.src.config import GAConfig
from oop.src.ga import GeneticAlgorithm
from oop.src.problems import KnapsackProblem, onemax_fitness as oop_onemax_fitness


def _measure_with_tracemalloc(fn: Callable[[], Any]) -> Tuple[Any, float, int]:
    tracemalloc.start()
    start = time.perf_counter()
    result = fn()
    elapsed = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, elapsed, peak


def _run_oop_onemax(config: GAConfig) -> Dict[str, Any]:
    def _task() -> Dict[str, Any]:
        ga = GeneticAlgorithm(config=config, fitness_fn=oop_onemax_fitness, rng=random.Random(config.seed))
        return ga.run().to_dict()

    result, elapsed, peak = _measure_with_tracemalloc(_task)
    result["runtime_seconds"] = float(elapsed)
    result["peak_memory_bytes"] = int(peak)
    return result


def _run_fp_onemax(config: GAConfig) -> Dict[str, Any]:
    def _task() -> Dict[str, Any]:
        return run_ga(
            chromosome_length=config.chromosome_length,
            population_size=config.population_size,
            tournament_k=config.tournament_k,
            crossover_probability=config.crossover_probability,
            elitism_count=config.elitism_count,
            generations=config.generations,
            seed=config.seed,
            fitness_fn=onemax_fitness,
        )

    result, elapsed, peak = _measure_with_tracemalloc(_task)
    result["runtime_seconds"] = float(elapsed)
    result["peak_memory_bytes"] = int(peak)
    return result


def _run_oop_knapsack(config: GAConfig, values: Tuple[int, ...], weights: Tuple[int, ...], capacity: int) -> Dict[str, Any]:
    def _task() -> Dict[str, Any]:
        problem = KnapsackProblem(values=values, weights=weights, capacity=capacity)
        ga = GeneticAlgorithm(config=config, fitness_fn=problem.fitness, rng=random.Random(config.seed))
        return ga.run().to_dict()

    result, elapsed, peak = _measure_with_tracemalloc(_task)
    result["runtime_seconds"] = float(elapsed)
    result["peak_memory_bytes"] = int(peak)
    result["capacity"] = capacity
    result["item_count"] = len(values)
    return result


def _run_fp_knapsack(config: GAConfig, values: Tuple[int, ...], weights: Tuple[int, ...], capacity: int) -> Dict[str, Any]:
    def _task() -> Dict[str, Any]:
        fitness_fn = knapsack_fitness_factory(values=values, weights=weights, capacity=capacity)
        return run_ga(
            chromosome_length=config.chromosome_length,
            population_size=config.population_size,
            tournament_k=config.tournament_k,
            crossover_probability=config.crossover_probability,
            elitism_count=config.elitism_count,
            generations=config.generations,
            seed=config.seed,
            fitness_fn=fitness_fn,
        )

    result, elapsed, peak = _measure_with_tracemalloc(_task)
    result["runtime_seconds"] = float(elapsed)
    result["peak_memory_bytes"] = int(peak)
    result["capacity"] = capacity
    result["item_count"] = len(values)
    return result


def _plot_comparison(
    oop_history: List[float],
    fp_history: List[float],
    oop_runtime: float,
    fp_runtime: float,
    oop_peak_memory_bytes: int,
    fp_peak_memory_bytes: int,
    title: str,
    output_path: Path,
) -> None:
    fig, (ax_oop, ax_fp) = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    fig.suptitle(title)

    generations_oop = range(1, len(oop_history) + 1)
    generations_fp = range(1, len(fp_history) + 1)
    oop_peak_kb = oop_peak_memory_bytes / 1024.0
    fp_peak_kb = fp_peak_memory_bytes / 1024.0

    ax_oop.plot(generations_oop, oop_history, linewidth=1.8)
    ax_oop.set_title(f"OOP | Runtime: {oop_runtime:.4f}s | Peak memory: {oop_peak_kb:.1f} KB")
    ax_oop.set_xlabel("Generation")
    ax_oop.set_ylabel("Best Fitness")
    ax_oop.grid(True, alpha=0.3)

    ax_fp.plot(generations_fp, fp_history, linewidth=1.8)
    ax_fp.set_title(f"FP | Runtime: {fp_runtime:.4f}s | Peak memory: {fp_peak_kb:.1f} KB")
    ax_fp.set_xlabel("Generation")
    ax_fp.set_ylabel("Best Fitness")
    ax_fp.grid(True, alpha=0.3)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    config = GAConfig()

    knapsack_rng = random.Random(config.seed)
    shared_knapsack = make_knapsack(config.chromosome_length, knapsack_rng)
    values = shared_knapsack["values"]
    weights = shared_knapsack["weights"]
    capacity = shared_knapsack["capacity"]

    oop_onemax = _run_oop_onemax(config)
    fp_onemax = _run_fp_onemax(config)
    oop_knapsack = _run_oop_knapsack(config, values, weights, capacity)
    fp_knapsack = _run_fp_knapsack(config, values, weights, capacity)

    onemax_plot_path = REPORTS_DIR / "onemax_curve.png"
    knapsack_plot_path = REPORTS_DIR / "knapsack_curve.png"

    _plot_comparison(
        oop_history=oop_onemax["fitness_history"],
        fp_history=fp_onemax["fitness_history"],
        oop_runtime=oop_onemax["runtime_seconds"],
        fp_runtime=fp_onemax["runtime_seconds"],
        oop_peak_memory_bytes=oop_onemax["peak_memory_bytes"],
        fp_peak_memory_bytes=fp_onemax["peak_memory_bytes"],
        title="Genetic Algorithm - OneMax",
        output_path=onemax_plot_path,
    )
    _plot_comparison(
        oop_history=oop_knapsack["fitness_history"],
        fp_history=fp_knapsack["fitness_history"],
        oop_runtime=oop_knapsack["runtime_seconds"],
        fp_runtime=fp_knapsack["runtime_seconds"],
        oop_peak_memory_bytes=oop_knapsack["peak_memory_bytes"],
        fp_peak_memory_bytes=fp_knapsack["peak_memory_bytes"],
        title="Genetic Algorithm - Knapsack",
        output_path=knapsack_plot_path,
    )

    output = {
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
        "onemax": {"oop": oop_onemax, "fp": fp_onemax},
        "knapsack": {"oop": oop_knapsack, "fp": fp_knapsack},
        "report_files": {
            "onemax_curve": str(onemax_plot_path),
            "knapsack_curve": str(knapsack_plot_path),
        },
    }

    with (REPORTS_DIR / "results_compare.json").open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print("Saved:", onemax_plot_path)
    print("Saved:", knapsack_plot_path)
    print("Saved:", REPORTS_DIR / "results_compare.json")


if __name__ == "__main__":
    main()
