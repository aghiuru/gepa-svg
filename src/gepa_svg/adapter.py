"""
adapter.py — Generic GEPA adapter: description → SVG → PNG → vision score.

Candidate structure:
    {"prompt": "<text prompt fed to the SVG generator>"}

Each unique evaluation saves three files:
    <run_id>.svg    — raw SVG markup
    <run_id>.png    — rasterised image
    <run_id>.json   — prompt, score, reason (or error)

Results are cached by prompt so re-evaluations (GEPA calls capture_traces=True
every iteration to build reflection traces) never hit the LLM twice.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cairosvg
import dspy
from gepa import EvaluationBatch

from gepa_svg.svg_generator import SVGGenerator
from gepa_svg.svg_scorer import SVGScorer


@dataclass
class _CachedResult:
    run_id: str
    svg: str
    png_path: Path
    score: int
    reason: str
    normalised: float


class SVGOptimiserAdapter:
    """Generic GEPA adapter for SVG prompt optimisation."""

    propose_new_texts = None  # use GEPA's default reflection-based proposer

    def __init__(self, description: str, output_dir: Path, generation_lm: dspy.LM, scoring_lm: dspy.LM):
        self.description = description
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.generator = SVGGenerator(lm=generation_lm)
        self.scorer = SVGScorer(lm=scoring_lm)
        self._cache: dict[str, _CachedResult] = {}

    def _generate(self, prompt: str, svg_path: Path) -> str:
        svg = self.generator(description=prompt)
        svg_path.write_text(svg, encoding="utf-8")
        return svg

    def _rasterise(self, svg: str, png_path: Path) -> None:
        cairosvg.svg2png(bytestring=svg.encode(), write_to=str(png_path))

    def _score(self, png_path: Path) -> tuple[int, str]:
        return self.scorer(description=self.description, png_path=png_path)

    def _log(self, log_path: Path, prompt: str, score: int, reason: str) -> None:
        log_path.write_text(
            json.dumps({"prompt": prompt, "score": score, "reason": reason}, indent=2),
            encoding="utf-8",
        )

    def _run_once(self, prompt: str) -> _CachedResult | None:
        """Generate, rasterise, score, log. Returns None on failure."""
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        svg_path = self.output_dir / f"{run_id}.svg"
        png_path = self.output_dir / f"{run_id}.png"
        log_path = self.output_dir / f"{run_id}.json"

        try:
            svg = self._generate(prompt, svg_path)
            self._rasterise(svg, png_path)
            score, reason = self._score(png_path)
            self._log(log_path, prompt, score, reason)
            print(f"  [{run_id}] score={score}/10 | {reason[:80]}", flush=True)
            print(f"           prompt: {prompt[:80]}", flush=True)
            return _CachedResult(run_id=run_id, svg=svg, png_path=png_path, score=score, reason=reason, normalised=score / 10.0)
        except Exception as exc:
            print(f"  [{run_id}] ERROR: {exc}", flush=True)
            log_path.write_text(json.dumps({"prompt": prompt, "error": str(exc)}, indent=2), encoding="utf-8")
            return None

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
                cached = self._run_once(prompt)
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
        dataset: list[dict[str, Any]] = []
        for traj, score in zip(eval_batch.trajectories or [], eval_batch.scores):
            dataset.append({
                "description": self.description,
                "current_prompt": traj.get("prompt", candidate["prompt"]),
                "score": traj.get("score", round(score * 10)),
                "reason": traj.get("reason", ""),
                "error": traj.get("error", ""),
            })
        return {"prompt": dataset}
