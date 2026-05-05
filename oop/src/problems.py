from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Tuple


def onemax_fitness(genes: List[int]) -> float:
    return float(sum(genes))


@dataclass(frozen=True)
class KnapsackProblem:
    values: Tuple[int, ...]
    weights: Tuple[int, ...]
    capacity: int

    def fitness(self, genes: List[int]) -> float:
        total_weight = sum(w for bit, w in zip(genes, self.weights) if bit)
        if total_weight > self.capacity:
            return 0.0
        return float(sum(v for bit, v in zip(genes, self.values) if bit))


def build_knapsack(item_count: int, rng: random.Random) -> KnapsackProblem:
    values = tuple(rng.randint(10, 100) for _ in range(item_count))
    weights = tuple(rng.randint(1, 30) for _ in range(item_count))
    capacity = int(0.4 * sum(weights))
    return KnapsackProblem(values=values, weights=weights, capacity=capacity)
