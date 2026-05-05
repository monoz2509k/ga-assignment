# GA Assignment

## Student Information

- Name: `<Your Full Name>`
- Student ID: `<Your Student ID>`

## Deliverable Structure

```text
ga-assignment/
  README.md
  oop/
    src/
    tests/
    run.py
  fp/
    src/
    tests/
    run.py
  reports/
    onemax_curve.png
    knapsack_curve.png
    results_oop.json
    results_fp.json
```

## Problem Setup

Both implementations solve the same two benchmark problems:

- **One Max** with chromosome length `L=100`
- **0/1 Knapsack** with `n=100` items and capacity `C = 0.4 * sum(weights)`

Shared GA configuration:

- Bitstring representation
- Population size: `100`
- Tournament selection: `k=3`
- One-point crossover: `p=0.9`
- Bit-flip mutation: `p=1/L` per bit
- Elitism: `e=2`
- Generations: `300`
- Seed: `42`

## How To Run

From `ga-assignment/`:

```bash
python oop/run.py
python fp/run.py
python reports/run_compare.py
```

Each version outputs:

- Fitness evolution over generations in JSON (`results_oop.json`, `results_fp.json`)
- Curves as PNG plots (`onemax_curve.png`, `knapsack_curve.png`)
- Final best fitness and runtime printed to console and saved in JSON

`reports/run_compare.py` additionally generates comparison images using the required filenames:

- `reports/onemax_curve.png` (both curves + runtime + peak memory)
- `reports/knapsack_curve.png` (both curves + runtime + peak memory)
- `reports/results_compare.json` (combined metrics for OOP and FP)

## Result Figures

![One Max Curve](reports/onemax_curve.png)

![Knapsack Curve](reports/knapsack_curve.png)

## Testing

Run minimal unit tests for both paradigms:

```bash
python -m unittest discover oop/tests
python -m unittest discover fp/tests
```

Covered behaviors:

- Fitness evaluation (One Max and Knapsack)
- Tournament selection
- One-point crossover
- Bit-flip mutation
- Improvement trend over generations with elitism
- Output schema/basic run invariants

## OOP Design Explanation

The OOP implementation organizes GA behavior into clear domain entities and strategy abstractions:

- `Chromosome` encapsulates genes and cached fitness.
- `Population` encapsulates random initialization, evaluation, best lookup, and elitism extraction.
- Strategy interfaces (`SelectionStrategy`, `CrossoverStrategy`, `MutationStrategy`) decouple operators from the GA engine.
- `GeneticAlgorithm` orchestrates the loop while depending on injected strategies, fitness function, config, and RNG.

This design emphasizes encapsulation, composability via polymorphism, and easy extension (e.g., swap tournament selection for roulette without changing the GA loop).

## FP Design Explanation

The FP implementation models GA as transformations over immutable tuples and pure functions:

- Individuals and populations are represented as tuples.
- Operators such as `tournament_select`, `one_point_crossover`, and `bitflip_mutation` are standalone functions.
- `next_generation` composes operators to create a new population without mutating inputs.
- `run_ga` drives the pipeline and returns a plain dictionary result.

This design emphasizes purity, explicit data flow, and function composition, making behavior easy to test in isolation.

## Reflection (<=500 words)

Both paradigms solve the same optimization tasks with equivalent GA parameters, but they shape code organization differently. In the OOP version, behavior is grouped around stateful entities (`Chromosome`, `Population`, `GeneticAlgorithm`) and strategy classes. This makes it straightforward to reason about responsibilities and swap operators through dependency injection. It also maps naturally to textbook GA concepts: a population object that can evaluate itself, produce elites, and expose the best individual. For extensibility in larger projects, this structure is convenient because new operators can be added as classes implementing shared interfaces.

The FP version treats the algorithm as a data pipeline. Population state is immutable and transformed each generation by pure functions. This style improves local reasoning: each function has explicit inputs and outputs with limited side effects. Testing is often simpler, because functions such as crossover and mutation are standalone and deterministic when the RNG is fixed. The trade-off is that the composition can feel less discoverable to people expecting domain objects, and passing many parameters between functions can become verbose as complexity grows.

In practice, the OOP approach is stronger when the system needs long-term extensibility with multiple interchangeable components and richer domain modeling. The FP approach is strong for correctness-oriented, transparent transformations and concise operator-level testing. For this assignment, both achieved convergence and produced consistent artifacts. If the next step were adding more operator families or multi-objective variants, I would likely keep the OOP shell for architecture but preserve FP-style pure operators internally where possible, combining the strengths of both paradigms.
