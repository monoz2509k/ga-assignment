from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, List

from .chromosome import Chromosome


@dataclass
class Population:
    individuals: List[Chromosome]

    @classmethod
    def random_population(
        cls, size: int, chromosome_length: int, rng: random.Random
    ) -> "Population":
        return cls(
            [
                Chromosome([rng.randint(0, 1) for _ in range(chromosome_length)])
                for _ in range(size)
            ]
        )

    def evaluate(self, fitness_fn: Callable[[List[int]], float]) -> None:
        for individual in self.individuals:
            individual.evaluate(fitness_fn)

    def best(self) -> Chromosome:
        return max(self.individuals, key=lambda c: c.fitness if c.fitness is not None else float("-inf"))

    def elites(self, count: int) -> List[Chromosome]:
        ranked = sorted(
            self.individuals,
            key=lambda c: c.fitness if c.fitness is not None else float("-inf"),
            reverse=True,
        )
        return [c.copy() for c in ranked[:count]]
