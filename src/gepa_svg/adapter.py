"""adapter.py — GEPA adapter: wires the evaluate and reflect phases into the GEPA protocol.

Implements the two methods GEPA calls:
  - evaluate()               → delegates to evaluate.py
  - make_reflective_dataset() → delegates to reflect.py

Results are cached by prompt so re-evaluations (GEPA calls capture_traces=True
every iteration to build reflection traces) never hit the LLM twice.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import dspy
from gepa import EvaluationBatch

from gepa_svg.evaluate import EvalResult, run_once
from gepa_svg.reflect import make_reflective_dataset as _make_reflective_dataset
from gepa_svg.svg_generator import SVGGenerator
from gepa_svg.svg_scorer import SVGScorer


class SVGOptimiserAdapter:
    """GEPA adapter for SVG prompt optimisation."""

    propose_new_texts = None  # use GEPA's default reflection-based proposer

    def __init__(self, description: str, output_dir: Path, generation_lm: dspy.LM, scoring_lm: dspy.LM):
        self.description = description
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.generator = SVGGenerator(lm=generation_lm)
        self.scorer = SVGScorer(lm=scoring_lm)
        self._cache: dict[str, EvalResult] = {}

    def evaluate(
        self,
        batch: list[None],
        candidate: dict[str, str],
        capture_traces: bool = False,
    ) -> EvaluationBatch:
        prompt = candidate["prompt"]
        scores: list[float] = []
        trajectories: list[dict] | None = [] if capture_traces else None

        for _ in batch:
            cached = self._cache.get(prompt)
            if cached is None:
                cached = run_once(
                    prompt=prompt,
                    description=self.description,
                    output_dir=self.output_dir,
                    generator=self.generator,
                    scorer=self.scorer,
                )
                if cached is not None:
                    self._cache[prompt] = cached

            if cached is not None:
                scores.append(cached.normalised)
                traj: dict[str, Any] = {
                    "prompt": prompt,
                    "svg": cached.svg,
                    "png_path": str(cached.png_path),
                    "score": cached.score,
                    "reason": cached.reason,
                }
            else:
                scores.append(0.0)
                traj = {"prompt": prompt, "error": "evaluation failed"}

            if capture_traces and trajectories is not None:
                trajectories.append(traj)

        return EvaluationBatch(outputs=scores, scores=scores, trajectories=trajectories)

    def make_reflective_dataset(
        self,
        candidate: dict[str, str],
        eval_batch: EvaluationBatch,
        components_to_update: list[str],
    ) -> dict[str, list[dict[str, Any]]]:
        return _make_reflective_dataset(candidate, eval_batch, self.description)
