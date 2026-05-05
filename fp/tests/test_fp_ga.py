from __future__ import annotations

import random
import sys
from pathlib import Path
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fp.src.ga_fp import (
    bitflip_mutation,
    knapsack_fitness_factory,
    onemax_fitness,
    one_point_crossover,
    run_ga,
    tournament_select,
)


class FPGATests(unittest.TestCase):
    def test_fitness_functions(self) -> None:
        self.assertEqual(onemax_fitness((1, 0, 1, 1)), 3.0)
        fitness = knapsack_fitness_factory(values=(10, 20), weights=(3, 4), capacity=5)
        self.assertEqual(fitness((1, 0)), 10.0)
        self.assertEqual(fitness((1, 1)), 0.0)

    def test_tournament_selection_returns_member(self) -> None:
        evaluated = (((0,), 0.0), ((1,), 1.0), ((1,), 2.0), ((0,), 3.0))
        selected = tournament_select(evaluated, 3, random.Random(42))
        self.assertIn(selected, tuple(map(lambda p: p[0], evaluated)))

    def test_tournament_selection_returns_global_best_when_sampling_all(self) -> None:
        evaluated = (((0, 0), 0.0), ((1, 0), 1.0), ((1, 1), 2.0))
        selected = tournament_select(evaluated, 3, random.Random(7))
        self.assertEqual(selected, (1, 1))

    def test_crossover_length_preserved(self) -> None:
        c1, c2 = one_point_crossover((1,) * 10, (0,) * 10, 1.0, random.Random(42))
        self.assertEqual(len(c1), 10)
        self.assertEqual(len(c2), 10)

    def test_crossover_returns_parents_when_probability_zero(self) -> None:
        p1, p2 = (1, 1, 1, 1), (0, 0, 0, 0)
        c1, c2 = one_point_crossover(p1, p2, 0.0, random.Random(42))
        self.assertEqual(c1, p1)
        self.assertEqual(c2, p2)

    def test_mutation_flips_all_with_probability_one(self) -> None:
        self.assertEqual(bitflip_mutation((1, 0, 1), 1.0, random.Random(42)), (0, 1, 0))

    def test_mutation_keeps_bits_with_probability_zero(self) -> None:
        original = (1, 0, 1, 1, 0)
        mutated = bitflip_mutation(original, 0.0, random.Random(42))
        self.assertEqual(mutated, original)

    def test_generation_improvement_with_elitism(self) -> None:
        result = run_ga(
            chromosome_length=20,
            population_size=30,
            tournament_k=3,
            crossover_probability=0.9,
            elitism_count=2,
            generations=25,
            seed=42,
            fitness_fn=onemax_fitness,
        )
        self.assertGreaterEqual(result["fitness_history"][-1], result["fitness_history"][0])

    def test_run_ga_output_contains_required_fields(self) -> None:
        generations = 15
        result = run_ga(
            chromosome_length=16,
            population_size=20,
            tournament_k=3,
            crossover_probability=0.9,
            elitism_count=2,
            generations=generations,
            seed=42,
            fitness_fn=onemax_fitness,
        )
        self.assertIn("fitness_history", result)
        self.assertIn("best_fitness", result)
        self.assertIn("runtime_seconds", result)
        self.assertEqual(len(result["fitness_history"]), generations)
        self.assertGreaterEqual(result["best_fitness"], result["fitness_history"][-1])
        self.assertGreaterEqual(result["runtime_seconds"], 0.0)


if __name__ == "__main__":
    unittest.main()
