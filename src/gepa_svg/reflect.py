"""reflect.py — GEPA reflect phase: evaluation traces → reflective dataset.

Prepares the structured dataset that the reflection LM uses to propose
improved candidates. Each entry describes what the current prompt produced
and why it scored the way it did.
"""

from __future__ import annotations

from typing import Any

from gepa import EvaluationBatch


def make_reflective_dataset(
    candidate: dict[str, str],
    eval_batch: EvaluationBatch,
    description: str,
) -> dict[str, list[dict[str, Any]]]:
    dataset: list[dict[str, Any]] = []
    for traj, score in zip(eval_batch.trajectories or [], eval_batch.scores):
        dataset.append({
            "description": description,
            "current_prompt": traj.get("prompt", candidate["prompt"]),
            "score": traj.get("score", round(score * 10)),
            "reason": traj.get("reason", ""),
            "error": traj.get("error", ""),
        })
    return {"prompt": dataset}
