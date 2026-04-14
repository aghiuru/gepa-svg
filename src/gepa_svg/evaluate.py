"""evaluate.py — GEPA evaluate phase expressed as a DSPy module.

SVGEvaluator is the student module passed to dspy.GEPA.compile(). It composes
the three LLM-touching steps of one evaluation cycle:

    generator (SVGGenerator) → rasteriser (CairoSVG) → scorer (SVGScorer)

Steps:
  1. Generate  — LLM produces SVG markup from the prompt (Signature instructions)
  2. Rasterise — CairoSVG converts SVG → PNG
  3. Score     — Vision LM scores PNG against description (0–10)
  4. Log       — Write JSON artifact with instructions / score / reason

Each call saves three files to output_dir:
    <run_id>.svg    — raw SVG markup
    <run_id>.png    — rasterised image
    <run_id>.json   — current instructions, score, reason (or error)
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import cairosvg
import dspy
from dspy import Example, Prediction
from dspy.teleprompt.gepa.gepa_utils import ScoreWithFeedback

from gepa_svg.svg_generator import SVGGenerator
from gepa_svg.svg_scorer import SVGScorer


class SVGEvaluator(dspy.Module):
    def __init__(self, output_dir: Path, scoring_lm: dspy.LM):
        self.generator = SVGGenerator()
        self.scorer = SVGScorer(lm=scoring_lm)
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def forward(self, description: str) -> Prediction:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        svg_path = self.output_dir / f"{run_id}.svg"
        png_path = self.output_dir / f"{run_id}.png"
        log_path = self.output_dir / f"{run_id}.json"

        # Step 1 — Generate SVG from prompt (using evolved Signature instructions)
        svg = self.generator(description=description)
        svg_path.write_text(svg, encoding="utf-8")

        # Step 2 — Rasterise SVG to PNG
        cairosvg.svg2png(bytestring=svg.encode(), write_to=str(png_path))

        # Step 3 — Score PNG against description
        score, reason = self.scorer(description=description, png_path=png_path)

        # Step 4 — Log result to JSON artifact
        instructions = self.generator.predict.signature.instructions
        log_path.write_text(
            json.dumps({"prompt": instructions, "score": score, "reason": reason}, indent=2),
            encoding="utf-8",
        )

        print(f"  [{run_id}] score={score}/10 | {reason[:80]}", flush=True)
        return Prediction(svg=svg, score=score, reason=reason, run_id=run_id, png_path=str(png_path))


def svg_metric(
    gold: Example,
    pred: Prediction,
    trace=None,
    pred_name: str | None = None,
    pred_trace=None,
) -> ScoreWithFeedback:
    """GEPA metric: normalised score + scorer reason as feedback."""
    if pred is None or not hasattr(pred, "score"):
        return ScoreWithFeedback(score=0.0, feedback="Evaluation failed.")
    return ScoreWithFeedback(score=pred.score / 10.0, feedback=pred.reason or f"Score: {pred.score}/10")
