"""Markdown report writer for an evolution run.

This module implements:
- write_run_summary: summarize generations, candidates, evaluations, selected parents, and final posterior weights into a human-readable Markdown file."""

from __future__ import annotations

from pathlib import Path

from .schemas import GenerationResult, ModelNode


def write_run_summary(output_dir: Path, generations: list[GenerationResult], final_parents: list[ModelNode]) -> Path:
    lines: list[str] = []
    lines.append("# Bayesian Agent Evolution Single Run Summary")
    lines.append("")
    lines.append("## Final selected parents")
    lines.append("")
    lines.append("| rank | node_id | posterior | model family | features | mutation |")
    lines.append("|---:|---|---:|---|---|---|")
    for i, node in enumerate(final_parents, start=1):
        lines.append(
            f"| {i} | `{node.node_id}` | {node.posterior_weight or 0.0:.6f} | {node.model_family} | "
            f"{', '.join(node.feature_set)} | {node.mutation_type} |"
        )

    for gen in generations:
        lines.append("")
        lines.append(f"## Generation {gen.generation}")
        lines.append("")
        if gen.validation_reports:
            lines.append("### Data validation")
            lines.append("")
            lines.append("| variable | passed | source | missing_rate | rejection |")
            lines.append("|---|---:|---|---:|---|")
            for r in gen.validation_reports:
                lines.append(
                    f"| {r.variable_name} | {r.passed} | {r.source} | {r.missing_rate:.4f} | {r.rejection_reason or ''} |"
                )
        lines.append("")
        lines.append("### Candidate nodes")
        lines.append("")
        lines.append("| node_id | valid | prior | posterior | model family | features |")
        lines.append("|---|---:|---:|---:|---|---|")
        for node in sorted(gen.candidates, key=lambda n: n.posterior_weight or 0.0, reverse=True):
            lines.append(
                f"| `{node.node_id}` | {node.data_valid} | {node.prior_weight:.6f} | "
                f"{node.posterior_weight or 0.0:.6f} | {node.model_family} | {', '.join(node.feature_set)} |"
            )
        if gen.evaluations:
            lines.append("")
            lines.append("### Evaluation")
            lines.append("")
            lines.append("| node_id | BIC | holdout log predictive likelihood | train RMSE | generalization RMSE | holdout chi2 p approx |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for e in sorted(gen.evaluations, key=lambda x: x.evidence_score, reverse=True):
                p_text = "" if e.walk_forward_chi2_p_value is None else f"{e.walk_forward_chi2_p_value:.4g}"
                lines.append(
                    f"| `{e.node_id}` | {e.bic:.3f} | {e.evidence_score:.3f} | "
                    f"{e.train_rmse:.6f} | {e.walk_forward_rmse:.6f} | {p_text} |"
                )
        if gen.notes:
            lines.append("")
            lines.append("### Notes")
            lines.extend(f"- {x}" for x in gen.notes)
        pending = [n for n in gen.candidates if not n.data_valid]
        if pending:
            lines.append("")
            lines.append("### Pending or rejected nodes")
            lines.append("")
            lines.append("| node_id | features | reason |")
            lines.append("|---|---|---|")
            for node in pending:
                reason = "data validation failed or model gate failed"
                lines.append(f"| `{node.node_id}` | {', '.join(node.feature_set)} | {reason} |")

    path = output_dir / "final_summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path

