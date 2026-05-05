from dataclasses import dataclass


@dataclass(frozen=True)
class GAConfig:
    chromosome_length: int = 100
    population_size: int = 100
    tournament_k: int = 3
    crossover_probability: float = 0.9
    elitism_count: int = 2
    generations: int = 300
    seed: int = 42
