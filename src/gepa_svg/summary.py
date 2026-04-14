"""summary.py — Write a Markdown summary of a dspy.GEPA optimisation run."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

import dspy


@dataclass
class LogEntry:
    id: str
    prompt: str
    score: Optional[int] = None
    reason: Optional[str] = None
    error: Optional[str] = None


def _load_logs(output_dir: Path) -> list[LogEntry]:
    entries = []
    for path in sorted(output_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        entries.append(LogEntry(
            id=path.stem,
            prompt=data.get("prompt", ""),
            score=data.get("score"),
            reason=data.get("reason"),
            error=data.get("error"),
        ))
    return entries


def _instructions(module: dspy.Module) -> str:
    """Extract the evolved GenerateSVG instructions from an SVGEvaluator module."""
    return module.generator.predict.signature.instructions


def write_summary(
    output_dir: Path,
    description: str,
    generation_model: str,
    scoring_model: str,
    reflection_model: str,
    optimised: dspy.Module,
) -> tuple[Path, Union[LogEntry, None]]:
    dr = optimised.detailed_results
    best_score = dr.val_aggregate_scores[dr.best_idx]
    best_instructions = _instructions(dr.candidates[dr.best_idx])

    logs = _load_logs(output_dir)
    best_log = max(
        (e for e in logs if e.score is not None),
        key=lambda e: e.score,
        default=None,
    )

    ranked = sorted(
        zip(dr.candidates, dr.val_aggregate_scores),
        key=lambda x: x[1],
        reverse=True,
    )

    lines: list[str] = [
        f"# Optimisation Run — {output_dir.name}",
        "",
        f"**Description:** {description}  ",
        f"**Generation model:** {generation_model}  ",
        f"**Scoring model:** {scoring_model}  ",
        f"**Reflection model:** {reflection_model}  ",
        f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
        f"**Total candidates evaluated:** {len(dr.candidates)}  ",
        f"**Total scoring calls:** {dr.total_metric_calls}  ",
        "",
        "---",
        "",
        "## Best Prompt",
        "",
        f"**Score:** {best_score:.2f} / 1.00  ",
        "",
        "```",
        best_instructions,
        "```",
        "",
    ]

    if best_log:
        lines += [
            f"**Best run ID:** `{best_log.id}`  ",
            "",
            f"![best image]({best_log.id}.png)",
            "",
        ]

    lines += [
        "---",
        "",
        "## All Candidates (ranked)",
        "",
        "| Rank | Score | Instructions |",
        "|------|-------|--------------|",
    ]

    for rank, (module, score) in enumerate(ranked, 1):
        preview = _instructions(module).replace("\n", " ")
        if len(preview) > 120:
            preview = preview[:120] + "…"
        lines.append(f"| {rank} | {score:.2f} | {preview} |")

    lines += ["", "---", "", "## Individual Evaluations", ""]

    for entry in logs:
        lines.append(f"### `{entry.id}`")
        lines.append("")
        lines.append(f"**Prompt:** {entry.prompt}  ")
        if entry.score is not None:
            lines.append(f"**Score:** {entry.score}/10  ")
        if entry.reason:
            lines.append(f"**Reason:** {entry.reason}  ")
        if entry.error:
            lines.append(f"**Error:** {entry.error}  ")
        if (output_dir / f"{entry.id}.png").exists():
            lines.append(f"**Image:** ![]({entry.id}.png)  ")
        if (output_dir / f"{entry.id}.svg").exists():
            lines.append(f"**SVG:** [{entry.id}.svg]({entry.id}.svg)  ")
        lines.append("")

    summary_path = output_dir / "summary.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    return summary_path, best_log
