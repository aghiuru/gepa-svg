"""evaluate.py — GEPA evaluate phase: prompt → SVG → PNG → score.

Steps:
  1. Generate  — LLM produces SVG markup from the prompt
  2. Rasterise — CairoSVG converts SVG → PNG
  3. Score     — Vision LM scores PNG against description (0–10)
  4. Log       — Write JSON artifact with prompt / score / reason

Each call saves three files to output_dir:
    <run_id>.svg    — raw SVG markup
    <run_id>.png    — rasterised image
    <run_id>.json   — prompt, score, reason (or error)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cairosvg

from gepa_svg.svg_generator import SVGGenerator
from gepa_svg.svg_scorer import SVGScorer


@dataclass
class EvalResult:
    run_id: str
    svg: str
    png_path: Path
    score: int
    reason: str
    normalised: float


def run_once(
    prompt: str,
    description: str,
    output_dir: Path,
    generator: SVGGenerator,
    scorer: SVGScorer,
) -> EvalResult | None:
    """Run one evaluation cycle. Returns None on failure."""
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    svg_path = output_dir / f"{run_id}.svg"
    png_path = output_dir / f"{run_id}.png"
    log_path = output_dir / f"{run_id}.json"

    try:
        # Step 1 — Generate SVG from prompt
        svg = generator(description=prompt)
        svg_path.write_text(svg, encoding="utf-8")

        # Step 2 — Rasterise SVG to PNG
        cairosvg.svg2png(bytestring=svg.encode(), write_to=str(png_path))

        # Step 3 — Score PNG against description
        score, reason = scorer(description=description, png_path=png_path)

        # Step 4 — Log result to JSON artifact
        log_path.write_text(
            json.dumps({"prompt": prompt, "score": score, "reason": reason}, indent=2),
            encoding="utf-8",
        )

        print(f"  [{run_id}] score={score}/10 | {reason[:80]}", flush=True)
        print(f"           prompt: {prompt[:80]}", flush=True)
        return EvalResult(
            run_id=run_id, svg=svg, png_path=png_path,
            score=score, reason=reason, normalised=score / 10.0,
        )
    except Exception as exc:
        print(f"  [{run_id}] ERROR: {exc}", flush=True)
        log_path.write_text(
            json.dumps({"prompt": prompt, "error": str(exc)}, indent=2),
            encoding="utf-8",
        )
        return None
