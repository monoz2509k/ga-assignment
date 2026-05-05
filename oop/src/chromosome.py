from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional


@dataclass
class Chromosome:
    genes: List[int]
    fitness: Optional[float] = None

    def copy(self) -> "Chromosome":
        return Chromosome(self.genes[:], self.fitness)

    def evaluate(self, fitness_fn: Callable[[List[int]], float]) -> float:
        self.fitness = fitness_fn(self.genes)
        return self.fitness
