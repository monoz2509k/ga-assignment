from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Callable, Dict, List

from .config import GAConfig
from .population import Population
from .strategies import (
    BitFlipMutation,
    MutationStrategy,
    OnePointCrossover,
    CrossoverStrategy,
    SelectionStrategy,
    TournamentSelection,
)


@dataclass
class GARunResult:
    best_fitness: float
    fitness_history: List[float]
    runtime_seconds: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "best_fitness": self.best_fitness,
            "fitness_history": self.fitness_history,
            "runtime_seconds": self.runtime_seconds,
        }


class GeneticAlgorithm:
    def __init__(
        self,
        config: GAConfig,
        fitness_fn: Callable[[List[int]], float],
        rng: random.Random,
        selection_strategy: SelectionStrategy | None = None,
        crossover_strategy: CrossoverStrategy | None = None,
        mutation_strategy: MutationStrategy | None = None,
    ) -> None:
        self.config = config
        self.fitness_fn = fitness_fn
        self.rng = rng
        self.selection_strategy = selection_strategy or TournamentSelection(config.tournament_k)
        self.crossover_strategy = crossover_strategy or OnePointCrossover(config.crossover_probability)
        self.mutation_strategy = mutation_strategy or BitFlipMutation(1.0 / config.chromosome_length)

    def run(self) -> GARunResult:
        start = time.perf_counter()
        population = Population.random_population(
            self.config.population_size, self.config.chromosome_length, self.rng
        )
        population.evaluate(self.fitness_fn)
        history: List[float] = []

        for _ in range(self.config.generations):
            history.append(float(population.best().fitness or 0.0))
            elites = population.elites(self.config.elitism_count)
            next_generation = elites[:]

            while len(next_generation) < self.config.population_size:
                p1 = self.selection_strategy.select(population.individuals, self.rng)
                p2 = self.selection_strategy.select(population.individuals, self.rng)
                c1, c2 = self.crossover_strategy.crossover(p1, p2, self.rng)
                m1 = self.mutation_strategy.mutate(c1, self.rng)
                m2 = self.mutation_strategy.mutate(c2, self.rng)
                next_generation.append(m1)
                if len(next_generation) < self.config.population_size:
                    next_generation.append(m2)

            population = Population(next_generation)
            population.evaluate(self.fitness_fn)

        best_fitness = float(population.best().fitness or 0.0)
        runtime = time.perf_counter() - start
        return GARunResult(best_fitness=best_fitness, fitness_history=history, runtime_seconds=runtime)
