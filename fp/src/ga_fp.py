from __future__ import annotations

import random
import time
from functools import reduce
from typing import Callable, Dict, List, Sequence, Tuple

BitString = Tuple[int, ...]
Population = Tuple[BitString, ...]


def random_individual(length: int, rng: random.Random) -> BitString:
    return tuple(map(lambda _: rng.randint(0, 1), range(length)))


def random_population(size: int, length: int, rng: random.Random) -> Population:
    return tuple(map(lambda _: random_individual(length, rng), range(size)))


def onemax_fitness(individual: BitString) -> float:
    return float(sum(individual))


def make_knapsack(item_count: int, rng: random.Random) -> Dict[str, object]:
    values = tuple(map(lambda _: rng.randint(10, 100), range(item_count)))
    weights = tuple(map(lambda _: rng.randint(1, 30), range(item_count)))
    capacity = int(0.4 * sum(weights))
    return {"values": values, "weights": weights, "capacity": capacity}


def knapsack_fitness_factory(values: Sequence[int], weights: Sequence[int], capacity: int) -> Callable[[BitString], float]:
    def _fitness(individual: BitString) -> float:
        total_weight = reduce(
            lambda acc, bw: acc + (bw[1] if bw[0] else 0),
            zip(individual, weights),
            0,
        )
        if total_weight > capacity:
            return 0.0
        return float(
            reduce(
                lambda acc, bv: acc + (bv[1] if bv[0] else 0),
                zip(individual, values),
                0,
            )
        )

    return _fitness


def evaluate_population(population: Population, fitness_fn: Callable[[BitString], float]) -> Tuple[Tuple[BitString, float], ...]:
    return tuple(map(lambda ind: (ind, fitness_fn(ind)), population))


def tournament_select(evaluated: Tuple[Tuple[BitString, float], ...], k: int, rng: random.Random) -> BitString:
    sampled = tuple(rng.sample(evaluated, k))
    return max(sampled, key=lambda pair: pair[1])[0]


def one_point_crossover(parent1: BitString, parent2: BitString, probability: float, rng: random.Random) -> Tuple[BitString, BitString]:
    if rng.random() >= probability:
        return parent1, parent2
    point = rng.randint(1, len(parent1) - 1)
    return (
        parent1[:point] + parent2[point:],
        parent2[:point] + parent1[point:],
    )


def bitflip_mutation(individual: BitString, bit_probability: float, rng: random.Random) -> BitString:
    return tuple(map(lambda bit: 1 - bit if rng.random() < bit_probability else bit, individual))


def next_generation(
    evaluated: Tuple[Tuple[BitString, float], ...],
    population_size: int,
    elitism_count: int,
    tournament_k: int,
    crossover_probability: float,
    mutation_probability: float,
    rng: random.Random,
) -> Population:
    elites = tuple(map(lambda pair: pair[0], sorted(evaluated, key=lambda p: p[1], reverse=True)[:elitism_count]))
    offspring: List[BitString] = list(elites)
    while len(offspring) < population_size:
        p1 = tournament_select(evaluated, tournament_k, rng)
        p2 = tournament_select(evaluated, tournament_k, rng)
        c1, c2 = one_point_crossover(p1, p2, crossover_probability, rng)
        m1 = bitflip_mutation(c1, mutation_probability, rng)
        m2 = bitflip_mutation(c2, mutation_probability, rng)
        offspring.append(m1)
        if len(offspring) < population_size:
            offspring.append(m2)
    return tuple(offspring)


def run_ga(
    chromosome_length: int,
    population_size: int,
    tournament_k: int,
    crossover_probability: float,
    elitism_count: int,
    generations: int,
    seed: int,
    fitness_fn: Callable[[BitString], float],
) -> Dict[str, object]:
    rng = random.Random(seed)
    mutation_probability = 1.0 / chromosome_length
    population = random_population(population_size, chromosome_length, rng)

    start = time.perf_counter()
    history: List[float] = []
    for _ in range(generations):
        evaluated = evaluate_population(population, fitness_fn)
        history.append(max(map(lambda pair: pair[1], evaluated)))
        population = next_generation(
            evaluated=evaluated,
            population_size=population_size,
            elitism_count=elitism_count,
            tournament_k=tournament_k,
            crossover_probability=crossover_probability,
            mutation_probability=mutation_probability,
            rng=rng,
        )

    final_eval = evaluate_population(population, fitness_fn)
    best_fitness = max(map(lambda pair: pair[1], final_eval))
    runtime = time.perf_counter() - start

    return {
        "best_fitness": float(best_fitness),
        "fitness_history": list(map(float, history)),
        "runtime_seconds": runtime,
    }
