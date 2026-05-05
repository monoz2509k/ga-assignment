from __future__ import annotations

import random
import sys
from pathlib import Path
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from oop.src.chromosome import Chromosome
from oop.src.config import GAConfig
from oop.src.ga import GeneticAlgorithm
from oop.src.problems import KnapsackProblem, onemax_fitness
from oop.src.strategies import BitFlipMutation, OnePointCrossover, TournamentSelection


class OOPGATests(unittest.TestCase):
    def test_fitness_functions(self) -> None:
        self.assertEqual(onemax_fitness([1, 0, 1, 1]), 3.0)
        kp = KnapsackProblem(values=(10, 20), weights=(3, 4), capacity=5)
        self.assertEqual(kp.fitness([1, 0]), 10.0)
        self.assertEqual(kp.fitness([1, 1]), 0.0)

    def test_tournament_selection_picks_valid_individual(self) -> None:
        pop = [Chromosome([0], fitness=float(i)) for i in range(5)]
        selector = TournamentSelection(k=3)
        chosen = selector.select(pop, random.Random(42))
        self.assertIn(chosen.fitness, {0.0, 1.0, 2.0, 3.0, 4.0})

    def test_tournament_selection_returns_best_when_sampling_all(self) -> None:
        pop = [Chromosome([0], fitness=1.0), Chromosome([1], fitness=4.0), Chromosome([0], fitness=2.0)]
        selector = TournamentSelection(k=3)
        chosen = selector.select(pop, random.Random(7))
        self.assertEqual(chosen.fitness, 4.0)

    def test_crossover_length_preserved(self) -> None:
        cross = OnePointCrossover(probability=1.0)
        p1 = Chromosome([1] * 10, fitness=10.0)
        p2 = Chromosome([0] * 10, fitness=0.0)
        c1, c2 = cross.crossover(p1, p2, random.Random(42))
        self.assertEqual(len(c1.genes), 10)
        self.assertEqual(len(c2.genes), 10)
        self.assertNotEqual(c1.genes, p1.genes)

    def test_crossover_returns_copies_when_probability_zero(self) -> None:
        cross = OnePointCrossover(probability=0.0)
        p1 = Chromosome([1, 1, 1], fitness=3.0)
        p2 = Chromosome([0, 0, 0], fitness=0.0)
        c1, c2 = cross.crossover(p1, p2, random.Random(42))
        self.assertEqual(c1.genes, p1.genes)
        self.assertEqual(c2.genes, p2.genes)
        self.assertIsNot(c1, p1)
        self.assertIsNot(c2, p2)

    def test_mutation_flips_bits_when_probability_one(self) -> None:
        mut = BitFlipMutation(bit_probability=1.0)
        mutated = mut.mutate(Chromosome([1, 0, 1]), random.Random(42))
        self.assertEqual(mutated.genes, [0, 1, 0])

    def test_mutation_keeps_bits_when_probability_zero(self) -> None:
        mut = BitFlipMutation(bit_probability=0.0)
        mutated = mut.mutate(Chromosome([1, 0, 1]), random.Random(42))
        self.assertEqual(mutated.genes, [1, 0, 1])

    def test_generation_improvement_with_elitism(self) -> None:
        config = GAConfig(chromosome_length=20, population_size=30, generations=25, elitism_count=2)
        ga = GeneticAlgorithm(config=config, fitness_fn=onemax_fitness, rng=random.Random(42))
        result = ga.run()
        self.assertGreaterEqual(result.fitness_history[-1], result.fitness_history[0])

    def test_run_result_has_required_fields_and_lengths(self) -> None:
        generations = 15
        config = GAConfig(chromosome_length=16, population_size=20, generations=generations, elitism_count=2)
        ga = GeneticAlgorithm(config=config, fitness_fn=onemax_fitness, rng=random.Random(42))
        result = ga.run()
        self.assertEqual(len(result.fitness_history), generations)
        self.assertGreaterEqual(result.best_fitness, result.fitness_history[-1])
        self.assertGreaterEqual(result.runtime_seconds, 0.0)


if __name__ == "__main__":
    unittest.main()
