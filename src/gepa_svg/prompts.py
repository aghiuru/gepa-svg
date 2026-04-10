"""prompts.py — Prompt templates and runtime configuration."""

from dataclasses import dataclass


REFLECTION_PROMPT_TEMPLATE = """You are helping improve a text prompt used to instruct an LLM to draw an SVG image.

The current drawing prompt is:
```
<curr_instructions>
```

Below are examples of SVG images generated from this prompt, each scored by a vision model on how well the image matches the target description. Higher scores are better (max 10).
```
<inputs_outputs_feedback>
```

Write an improved drawing prompt that will produce a better SVG image. The prompt must:
- Be a direct instruction to draw something (NOT an evaluation rubric or scoring guide)
- Describe visual elements, style, composition, colours clearly
- Address the weaknesses identified in the scores and reasons above

Provide the new drawing prompt within ``` blocks."""


@dataclass
class OptimiseConfig:
    max_metric_calls: int = 30
    n_evals_per_candidate: int = 2
    reflection_minibatch_size: int = 2
    candidate_selection_strategy: str = "pareto"
