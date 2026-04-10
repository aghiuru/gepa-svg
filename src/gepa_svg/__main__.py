"""Allows: python -m gepa_svg <description>  or  poetry run optimise <description>"""

import argparse
import sys

# Ensure stdout/stderr are flushed immediately so progress is visible in the terminal
sys.stdout.reconfigure(line_buffering=True)  # type: ignore[attr-defined]

from datetime import datetime
from pathlib import Path

import gepa

from gepa_svg.adapter import SVGOptimiserAdapter
from gepa_svg.prompts import REFLECTION_PROMPT_TEMPLATE, OptimiseConfig
from gepa_svg.lm_setup import configure
from gepa_svg.summary import write_summary


def optimise(description: str, config: OptimiseConfig | None = None) -> None:
    if config is None:
        config = OptimiseConfig()

    generation_lm, scoring_lm, reflection_model = configure()
    print(f"Generation model : {generation_lm.model}")
    print(f"Scoring model    : {scoring_lm.model}")
    print(f"Reflection model : {reflection_model}")
    print(f"Description      : {description}\n")

    dataset = [None] * config.n_evals_per_candidate
    output_dir = Path("output") / datetime.now().strftime("%Y%m%d_%H%M%S")

    result = gepa.optimize(
        seed_candidate={"prompt": description},
        trainset=dataset,
        valset=dataset,
        adapter=SVGOptimiserAdapter(description=description, output_dir=output_dir, generation_lm=generation_lm, scoring_lm=scoring_lm),
        reflection_lm=reflection_model,
        max_metric_calls=config.max_metric_calls,
        reflection_minibatch_size=config.reflection_minibatch_size,
        candidate_selection_strategy=config.candidate_selection_strategy,
        display_progress_bar=True,
        cache_evaluation=True,
        reflection_prompt_template=REFLECTION_PROMPT_TEMPLATE,
    )

    best = result.best_candidate
    best_score = result.val_aggregate_scores[result.best_idx]
    summary_path, best_log = write_summary(
        output_dir, description, generation_lm.model, result,
        scoring_model=scoring_lm.model, reflection_model=reflection_model,
    )

    print("\n" + "=" * 60)
    print(f"Best prompt:\n  {best['prompt']}")
    print(f"Best score : {best_score:.2f} (normalised 0–1)")
    if best_log:
        print(f"Best run ID: {best_log.id}", flush=True)
        print(f"Best image : {output_dir / f'{best_log.id}.png'}", flush=True)
    print(f"Summary    : {summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Optimise an SVG-generation prompt for a given description."
    )
    parser.add_argument("description", help="What to draw, e.g. 'a pelican riding a bicycle'")
    parser.add_argument(
        "--max-calls", type=int, default=30, help="Total vision-scoring calls budget (default: 30)"
    )
    args = parser.parse_args()
    optimise(args.description, OptimiseConfig(max_metric_calls=args.max_calls))


if __name__ == "__main__":
    main()
