"""prompts.py — Runtime configuration for the optimisation run."""

from dataclasses import dataclass


@dataclass
class OptimiseConfig:
    max_metric_calls: int = 30
    n_evals_per_candidate: int = 2
    reflection_minibatch_size: int = 2
    candidate_selection_strategy: str = "pareto"
