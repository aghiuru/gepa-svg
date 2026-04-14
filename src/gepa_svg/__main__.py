"""Allows: python -m gepa_svg <description>  or  poetry run optimise <description>"""

import argparse
import json
import sys

# Ensure stdout/stderr are flushed immediately so progress is visible in the terminal
sys.stdout.reconfigure(line_buffering=True)  # type: ignore[attr-defined]

from datetime import datetime
from pathlib import Path

import dspy
from dspy.teleprompt import GEPA

from gepa_svg.evaluate import SVGEvaluator, svg_metric
from gepa_svg.config import OptimiseConfig
from gepa_svg.lm_setup import configure
from gepa_svg.summary import write_summary


def optimise(
    description: str | None = None,
    config: OptimiseConfig | None = None,
    resume_dir: Path | None = None,
) -> None:
    if config is None:
        config = OptimiseConfig()

    if resume_dir is not None:
        run_meta = json.loads((resume_dir / "run.json").read_text())
        description = description or run_meta["description"]
        output_dir = resume_dir
        print(f"Resuming from: {resume_dir}")
    else:
        assert description is not None, "description is required for a fresh run"
        output_dir = Path("output") / datetime.now().strftime("%Y%m%d_%H%M%S")

    generation_lm, scoring_lm, reflection_lm = configure()
    print(f"Generation model : {generation_lm.model}")
    print(f"Scoring model    : {scoring_lm.model}")
    print(f"Reflection model : {reflection_lm.model}")
    print(f"Description      : {description}\n")

    if resume_dir is None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "run.json").write_text(json.dumps({
            "description": description,
            "generation_model": generation_lm.model,
            "scoring_model": scoring_lm.model,
            "reflection_model": reflection_lm.model,
        }, indent=2))

    student = SVGEvaluator(output_dir=output_dir, scoring_lm=scoring_lm)

    example = dspy.Example(description=description).with_inputs("description")
    trainset = [example] * config.n_evals_per_candidate
    valset   = [example] * config.n_evals_per_candidate

    gepa = GEPA(
        metric=svg_metric,
        max_metric_calls=config.max_metric_calls,
        reflection_lm=reflection_lm,
        reflection_minibatch_size=config.reflection_minibatch_size,
        candidate_selection_strategy=config.candidate_selection_strategy,
        log_dir=str(output_dir),
        track_stats=True,
        perfect_score=1.0,
        failure_score=0.0,
    )
    optimised = gepa.compile(student, trainset=trainset, valset=valset)

    dr = optimised.detailed_results
    best_score = dr.val_aggregate_scores[dr.best_idx]
    best_instructions = optimised.generator.predict.signature.instructions

    summary_path, best_log = write_summary(
        output_dir=output_dir,
        description=description,
        generation_model=generation_lm.model,
        scoring_model=scoring_lm.model,
        reflection_model=reflection_lm.model,
        optimised=optimised,
    )

    print("\n" + "=" * 60)
    print(f"Best instructions:\n  {best_instructions}")
    print(f"Best score : {best_score:.2f} (normalised 0–1)")
    if best_log:
        print(f"Best run ID: {best_log.id}", flush=True)
        print(f"Best image : {output_dir / f'{best_log.id}.png'}", flush=True)
    print(f"Summary    : {summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Optimise an SVG-generation prompt for a given description."
    )
    parser.add_argument("description", nargs="?", help="What to draw, e.g. 'a pelican riding a bicycle'")
    parser.add_argument(
        "--max-calls", type=int, default=30, help="Total vision-scoring calls budget (default: 30)"
    )
    parser.add_argument(
        "--resume", metavar="DIR", help="Resume from a previous output directory"
    )
    args = parser.parse_args()

    if args.resume is None and args.description is None:
        parser.error("description is required unless --resume is specified")

    optimise(
        description=args.description,
        config=OptimiseConfig(max_metric_calls=args.max_calls),
        resume_dir=Path(args.resume) if args.resume else None,
    )


if __name__ == "__main__":
    main()
