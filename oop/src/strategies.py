from __future__ import annotations

import random
from abc import ABC, abstractmethod
from typing import List, Tuple

from .chromosome import Chromosome


class SelectionStrategy(ABC):
    @abstractmethod
    def select(self, population: List[Chromosome], rng: random.Random) -> Chromosome:
        raise NotImplementedError


class TournamentSelection(SelectionStrategy):
    def __init__(self, k: int) -> None:
        self.k = k

    def select(self, population: List[Chromosome], rng: random.Random) -> Chromosome:
        competitors = rng.sample(population, self.k)
        best = max(competitors, key=lambda c: c.fitness if c.fitness is not None else float("-inf"))
        return best.copy()


class CrossoverStrategy(ABC):
    @abstractmethod
    def crossover(
        self, parent1: Chromosome, parent2: Chromosome, rng: random.Random
    ) -> Tuple[Chromosome, Chromosome]:
        raise NotImplementedError


class OnePointCrossover(CrossoverStrategy):
    def __init__(self, probability: float) -> None:
        self.probability = probability

    def crossover(
        self, parent1: Chromosome, parent2: Chromosome, rng: random.Random
    ) -> Tuple[Chromosome, Chromosome]:
        length = len(parent1.genes)
        if rng.random() >= self.probability:
            return parent1.copy(), parent2.copy()
        point = rng.randint(1, length - 1)
        child1 = Chromosome(parent1.genes[:point] + parent2.genes[point:])
        child2 = Chromosome(parent2.genes[:point] + parent1.genes[point:])
        return child1, child2


class MutationStrategy(ABC):
    @abstractmethod
    def mutate(self, chromosome: Chromosome, rng: random.Random) -> Chromosome:
        raise NotImplementedError


class BitFlipMutation(MutationStrategy):
    def __init__(self, bit_probability: float) -> None:
        self.bit_probability = bit_probability

    def mutate(self, chromosome: Chromosome, rng: random.Random) -> Chromosome:
        mutated = [
            1 - bit if rng.random() < self.bit_probability else bit
            for bit in chromosome.genes
        ]
        return Chromosome(mutated)
