"""Visualization and Markdown-report artifacts for evolution runs.

This module implements:
- Graphviz tree export and PNG drawing for model lineages.
- Prediction-vs-actual plots for selected/best nodes.
- Evolution-report writer combining node metadata, evaluations, validation reports, and LLM analyses.
- write_evolution_visualizations: top-level visualization artifact generator."""

from __future__ import annotations

from pathlib import Path
from textwrap import shorten

import numpy as np
import pandas as pd

from .evaluator import _fit_ols, _fit_ridge, _make_design_matrix
from .schemas import EvaluationResult, GenerationResult, ModelNode, to_dict
from .utils import write_json


def _evaluation_map(
    generations: list[GenerationResult],
    root_evaluation: EvaluationResult | None,
    initial_evaluations: list[EvaluationResult] | None = None,
) -> dict[str, EvaluationResult]:
    out: dict[str, EvaluationResult] = {}
    if root_evaluation is not None:
        out["g0_root_momentum"] = root_evaluation
    for ev in initial_evaluations or []:
        out[ev.node_id] = ev
    for gen in generations:
        for ev in gen.evaluations:
            out[ev.node_id] = ev
    return out


def _short_feature_text(features: list[str], max_len: int = 62) -> str:
    text = ", ".join(features)
    return shorten(text, width=max_len, placeholder="...")


def _node_label(node: ModelNode, ev: EvaluationResult | None) -> str:
    lines = [
        shorten(node.node_id, width=44, placeholder="..."),
        f"model: {node.model_family}",
        f"posterior: {(node.posterior_weight or 0.0):.3f}",
        f"features: {_short_feature_text(node.feature_set)}",
    ]
    if ev is not None:
        p_value = ev.walk_forward_chi2_p_value
        lines.extend([
            f"BIC: {ev.bic:.1f}",
            f"holdout logPL: {ev.evidence_score:.1f}",
            f"train RMSE: {ev.train_rmse:.4f}",
            f"generalization RMSE: {ev.walk_forward_rmse:.4f}",
        ])
        if p_value is not None:
            lines.append(f"holdout chi2 p: {p_value:.3g}")
    elif not node.data_valid:
        lines.append("pending/rejected")
    return "\n".join(lines)


def _node_color(node: ModelNode) -> tuple[float, float, float]:
    if not node.data_valid:
        return (0.82, 0.82, 0.82)
    posterior = max(0.0, min(1.0, float(node.posterior_weight or 0.0)))
    # White-to-green scale.
    return (0.90 - 0.45 * posterior, 0.96, 0.90 - 0.55 * posterior)


def _write_tree_dot(output_dir: Path, nodes: dict[str, ModelNode], evals: dict[str, EvaluationResult]) -> Path:
    lines = ["digraph EvolutionTree {", "  rankdir=TB;", "  node [shape=box, style=rounded];"]
    for node_id, node in nodes.items():
        ev = evals.get(node_id)
        label = _node_label(node, ev).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
        lines.append(f'  "{node_id}" [label="{label}"];')
    for node_id, node in nodes.items():
        if node.parent_id and node.parent_id in nodes:
            lines.append(f'  "{node.parent_id}" -> "{node_id}";')
    lines.append("}")
    path = output_dir / "evolution_tree.dot"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _draw_tree_png(output_dir: Path, nodes: dict[str, ModelNode], evals: dict[str, EvaluationResult]) -> Path | None:
    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import FancyBboxPatch
    except Exception:
        return None

    by_gen: dict[int, list[ModelNode]] = {}
    for node in nodes.values():
        by_gen.setdefault(node.generation, []).append(node)
    for gen_nodes in by_gen.values():
        gen_nodes.sort(key=lambda n: (n.parent_id or "", n.node_id))

    positions: dict[str, tuple[float, float]] = {}
    max_width = max((len(v) for v in by_gen.values()), default=1)
    spacing_x = 4.25
    spacing_y = 2.25
    for gen, gen_nodes in sorted(by_gen.items()):
        width = len(gen_nodes)
        for i, node in enumerate(gen_nodes):
            x = (i - (width - 1) / 2.0) * spacing_x
            y = -gen * spacing_y
            positions[node.node_id] = (x, y)

    fig_w = max(12.0, max_width * 4.4)
    fig_h = max(6.0, (max(by_gen.keys(), default=0) + 1) * 3.0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_title("Bayesian Agent Evolution Tree", fontsize=14)
    ax.axis("off")

    for node in nodes.values():
        if not node.parent_id or node.parent_id not in positions or node.node_id not in positions:
            continue
        x0, y0 = positions[node.parent_id]
        x1, y1 = positions[node.node_id]
        ax.annotate(
            "",
            xy=(x1, y1 + 0.36),
            xytext=(x0, y0 - 0.36),
            arrowprops={"arrowstyle": "->", "color": "#666666", "lw": 1.2},
        )

    box_w = 3.55
    box_h = 1.02
    for node_id, node in nodes.items():
        x, y = positions[node_id]
        patch = FancyBboxPatch(
            (x - box_w / 2, y - box_h / 2),
            box_w,
            box_h,
            boxstyle="round,pad=0.04,rounding_size=0.04",
            linewidth=1.0,
            edgecolor="#444444",
            facecolor=_node_color(node),
        )
        ax.add_patch(patch)
        ax.text(
            x,
            y,
            _node_label(node, evals.get(node_id)),
            ha="center",
            va="center",
            fontsize=7.4,
            linespacing=1.15,
        )

    xs = [p[0] for p in positions.values()] or [0.0]
    ax.set_xlim(min(xs) - box_w, max(xs) + box_w)
    ax.set_ylim(-max(by_gen.keys(), default=0) * spacing_y - 1.2, 1.2)
    path = output_dir / "evolution_tree.png"
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _prediction_series(feature_store, node: ModelNode) -> pd.DataFrame | None:
    missing = [f for f in node.feature_set if f not in feature_store.available_features]
    if missing:
        return None
    cols = ["date", "usd_jpy", "target"] + node.feature_set
    if "usd_jpy" not in feature_store.df.columns:
        return None
    df = feature_store.df[cols].dropna().reset_index(drop=True)
    if len(df) < 50:
        return None

    y = df["target"].to_numpy(dtype=float)
    X_raw = df[node.feature_set].to_numpy(dtype=float)
    design_names, X, _ = _make_design_matrix(node.feature_set, X_raw, node.model_family)
    if node.model_family == "ridge_gaussian":
        beta, *_ = _fit_ridge(y, X, alpha=1.0)
    else:
        beta, *_ = _fit_ols(y, X)
    pred_target = np.column_stack([np.ones(len(X)), X]) @ beta
    out = df[["date", "usd_jpy", "target"] + node.feature_set].copy()
    out["actual_future_usd_jpy"] = out["usd_jpy"] * np.exp(out["target"])
    out["predicted_future_usd_jpy"] = out["usd_jpy"] * np.exp(pred_target)
    out["predicted_target"] = pred_target
    out["model_node_id"] = node.node_id
    out["model_family"] = node.model_family
    out["design_features"] = ", ".join(design_names)
    return out


def _draw_prediction_png(output_dir: Path, generations: list[GenerationResult], nodes: dict[str, ModelNode], feature_store) -> Path | None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return None

    selected_ids = ["g0_root_momentum"]
    for gen in generations:
        if gen.selected_parent_ids:
            selected_ids.append(gen.selected_parent_ids[0])

    selected_nodes: list[ModelNode] = []
    seen: set[str] = set()
    for node_id in selected_ids:
        if node_id in nodes and node_id not in seen:
            selected_nodes.append(nodes[node_id])
            seen.add(node_id)

    series = [(node, _prediction_series(feature_store, node)) for node in selected_nodes]
    series = [(node, df) for node, df in series if df is not None]
    if not series:
        return None

    fig, ax = plt.subplots(figsize=(14, 7))
    actual = series[0][1]
    ax.plot(actual["date"], actual["actual_future_usd_jpy"], color="#111111", lw=1.6, label="Realized future USD/JPY")

    for node, df in series:
        label = f"{node.generation}: {node.node_id} ({node.model_family})"
        ax.plot(df["date"], df["predicted_future_usd_jpy"], lw=1.1, alpha=0.82, label=shorten(label, width=68, placeholder="..."))

    ax.set_title("Root and Generation-Best USD/JPY Forecast Paths")
    ax.set_xlabel("Prediction date")
    ax.set_ylabel("Future USD/JPY level implied by predicted horizon return")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    path = output_dir / "prediction_time_paths.png"
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _draw_actual_y_png(output_dir: Path, feature_store) -> Path | None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return None
    if "date" not in feature_store.df.columns or "target" not in feature_store.df.columns:
        return None

    df = feature_store.df[["date", "target"]].dropna().copy()
    if df.empty:
        return None
    split_idx = max(1, int(len(df) * 0.8))
    split_date = df["date"].iloc[split_idx]

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(df["date"], df["target"], color="#111111", lw=1.0)
    ax.axvline(split_date, color="#d62728", lw=1.0, linestyle="--", label="Train/test split")
    ax.axhline(0.0, color="#666666", lw=0.8)
    if getattr(feature_store, "target_mode", "forecast_return") == "next_log_price_level":
        ax.set_title("Actual Y: Next-Month Log Rice Price Level")
        ax.set_ylabel("Y = log rice price[t+h]")
        path = output_dir / "actual_y_next_log_price_level.png"
    elif getattr(feature_store, "target_mode", "forecast_return") == "raw_price_level":
        ax.set_title("Actual Y: Current Raw Rice Price Level")
        ax.set_ylabel("Y = rice price[t] (yen per 60kg)")
        path = output_dir / "actual_y_raw_price_level.png"
    elif getattr(feature_store, "target_mode", "forecast_return") == "price_level":
        ax.set_title("Actual Y: Current Log Rice Price Level")
        ax.set_ylabel("Y = log rice price[t]")
        path = output_dir / "actual_y_log_price_level.png"
    else:
        ax.set_title("Actual Y: Future Horizon Log Return")
        ax.set_ylabel("Y = log S[t+h] - log S[t]")
        path = output_dir / "actual_y_log_return.png"
    ax.set_xlabel("Date")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _best_selected_node(generations: list[GenerationResult], nodes: dict[str, ModelNode]) -> ModelNode | None:
    if generations and generations[-1].selected_parent_ids:
        node_id = generations[-1].selected_parent_ids[0]
        return nodes.get(node_id)
    return nodes.get("g0_root_momentum")


def _draw_best_y_prediction_png(output_dir: Path, generations: list[GenerationResult], nodes: dict[str, ModelNode], feature_store) -> Path | None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return None
    node = _best_selected_node(generations, nodes)
    if node is None:
        return None
    df = _prediction_series(feature_store, node)
    if df is None or df.empty:
        return None

    split_idx = max(1, int(len(df) * 0.8))
    train = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()
    if test.empty:
        return None

    y_train = train["target"].to_numpy(dtype=float)
    X_train_raw = train[node.feature_set].to_numpy(dtype=float)
    X_all_raw = df[node.feature_set].to_numpy(dtype=float)
    _, X_train, _ = _make_design_matrix(node.feature_set, X_train_raw, node.model_family)
    _, X_all, _ = _make_design_matrix(node.feature_set, X_all_raw, node.model_family)
    if node.model_family == "ridge_gaussian":
        beta, *_ = _fit_ridge(y_train, X_train, alpha=1.0)
    else:
        beta, *_ = _fit_ols(y_train, X_train)
    df["test_split_predicted_y"] = np.column_stack([np.ones(len(X_all)), X_all]) @ beta
    test = df.iloc[split_idx:].copy()

    relative_floor = 0.01
    relative_error = (
        (test["test_split_predicted_y"].to_numpy(dtype=float) - test["target"].to_numpy(dtype=float))
        / np.maximum(np.abs(test["target"].to_numpy(dtype=float)), relative_floor)
    )
    pred_table = pd.DataFrame({
        "date": test["date"],
        "actual_y": test["target"],
        "predicted_y": test["test_split_predicted_y"],
        "relative_error": relative_error,
        "relative_error_percent": relative_error * 100.0,
        "model_node_id": node.node_id,
        "model_family": node.model_family,
    })
    pred_table.to_csv(output_dir / "test_y_predictions.csv", index=False)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    fig.suptitle(f"Test-Set Y Forecast Diagnostics: {node.node_id}", fontsize=14)

    axes[0].plot(test["date"], test["target"], color="#111111", lw=1.0, label="Actual test Y")
    axes[0].plot(test["date"], test["test_split_predicted_y"], color="#1f77b4", lw=1.0, alpha=0.9, label="Predicted test Y")
    axes[0].axhline(0.0, color="#666666", lw=0.8)
    axes[0].set_ylabel("Y = log S[t+h] - log S[t]")
    axes[0].legend(loc="best")
    axes[0].grid(True, alpha=0.25)

    axes[1].axhline(0.0, color="#555555", lw=0.8)
    axes[1].plot(test["date"], relative_error * 100.0, color="#d62728", lw=1.0)
    axes[1].set_ylabel("Relative error (%)")
    axes[1].set_xlabel("Prediction date")
    axes[1].grid(True, alpha=0.25)

    axes[1].text(
        0.01,
        0.95,
        "relative error = (pred - actual) / max(|actual|, 0.01)",
        transform=axes[1].transAxes,
        va="top",
        fontsize=8,
        color="#555555",
    )

    path = output_dir / "test_y_actual_predicted_relative_error.png"
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _draw_target_return_prediction_png(output_dir: Path, generations: list[GenerationResult], nodes: dict[str, ModelNode], feature_store) -> Path | None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return None
    node = _best_selected_node(generations, nodes)
    if node is None:
        return None
    df = _prediction_series(feature_store, node)
    if df is None or df.empty:
        return None

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    fig.suptitle(f"Target Return Prediction: {node.node_id}", fontsize=14)
    split_idx = max(1, int(len(df) * 0.8))
    train = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()
    if test.empty:
        return None

    y_train = train["target"].to_numpy(dtype=float)
    X_train_raw = train[node.feature_set].to_numpy(dtype=float)
    X_test_raw = test[node.feature_set].to_numpy(dtype=float)
    _, X_train, _ = _make_design_matrix(node.feature_set, X_train_raw, node.model_family)
    _, X_test, _ = _make_design_matrix(node.feature_set, X_test_raw, node.model_family)
    if node.model_family == "ridge_gaussian":
        beta, *_ = _fit_ridge(y_train, X_train, alpha=1.0)
    else:
        beta, *_ = _fit_ols(y_train, X_train)
    test["test_split_predicted_y"] = np.column_stack([np.ones(len(X_test)), X_test]) @ beta

    axes[0].plot(test["date"], test["target"], color="#111111", lw=1.0, label="Actual test Y")
    axes[0].plot(test["date"], test["test_split_predicted_y"], color="#1f77b4", lw=1.0, alpha=0.9, label="Predicted test Y")
    axes[0].axhline(0.0, color="#666666", lw=0.8)
    axes[0].set_ylabel("Horizon log return")
    axes[0].legend(loc="best")
    axes[0].grid(True, alpha=0.25)

    axes[1].scatter(test["target"], test["test_split_predicted_y"], s=12, alpha=0.45, color="#1f77b4")
    lim_min = float(min(test["target"].min(), test["test_split_predicted_y"].min()))
    lim_max = float(max(test["target"].max(), test["test_split_predicted_y"].max()))
    axes[1].plot([lim_min, lim_max], [lim_min, lim_max], color="#555555", lw=0.8)
    axes[1].set_xlabel("Actual horizon log return")
    axes[1].set_ylabel("Predicted horizon log return")
    axes[1].grid(True, alpha=0.25)

    path = output_dir / "test_y_actual_vs_predicted_scatter.png"
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _write_evolution_report(
    output_dir: Path,
    generations: list[GenerationResult],
    nodes: dict[str, ModelNode],
    evals: dict[str, EvaluationResult],
    analyses: list[object],
) -> Path:
    analysis_by_gen = {getattr(a, "generation", None): a for a in analyses}
    lines = [
        "# Evolution Report",
        "",
        "## Files",
        "",
        "- `evolution_tree.png`: top-down node tree with posterior and error summaries.",
        "- `actual_y_log_return.png`: actual target series, `Y = log S[t+h] - log S[t]`, with the train/test split marked.",
        "- `test_y_actual_predicted_relative_error.png`: test-set actual Y and predicted Y on the same axis, plus stabilized relative error.",
        "- `test_y_actual_vs_predicted_scatter.png`: test-set actual-vs-predicted Y diagnostics.",
        "- `evolution_tree.dot`: Graphviz-compatible tree source.",
        "- `collected_features.md`: collected feature catalog and time-axis audit.",
        "",
        "## Node Details",
        "",
    ]
    for node in sorted(nodes.values(), key=lambda n: (n.generation, n.node_id)):
        ev = evals.get(node.node_id)
        lines.extend([
            f"### {node.node_id}",
            "",
            f"- generation: {node.generation}",
            f"- parent: {node.parent_id or ''}",
            f"- model family: {node.model_family}",
            f"- posterior: {(node.posterior_weight or 0.0):.6f}",
            f"- features: {', '.join(node.feature_set)}",
            f"- mutation: {node.mutation_type}",
            f"- LLM reasoning: {node.llm_reason}",
        ])
        if ev is not None:
            lines.extend([
                f"- BIC: {ev.bic:.6f}",
                f"- evidence / holdout log predictive likelihood: {ev.evidence_score:.6f}",
                f"- train RMSE: {ev.train_rmse:.6f}",
                f"- generalization RMSE: {ev.walk_forward_rmse:.6f}",
                f"- holdout chi2 stat: {(ev.walk_forward_chi2_stat if ev.walk_forward_chi2_stat is not None else float('nan')):.6f}",
                f"- holdout chi2 df: {ev.walk_forward_chi2_df if ev.walk_forward_chi2_df is not None else ''}",
                f"- holdout chi2 p approx: {(ev.walk_forward_chi2_p_value if ev.walk_forward_chi2_p_value is not None else float('nan')):.6g}",
                f"- train-test gap: {ev.train_test_gap:.6f}",
            ])
        else:
            lines.append(f"- status: {'valid but not evaluated' if node.data_valid else 'pending/rejected'}")
        lines.append("")

    lines.append("## Generation Reports")
    for gen in generations:
        lines.extend([
            "",
            f"### Generation {gen.generation}",
            "",
            f"- selected parents: {', '.join(gen.selected_parent_ids)}",
        ])
        if gen.notes:
            lines.append("- notes:")
            lines.extend(f"  - {note}" for note in gen.notes)
        if gen.validation_reports:
            lines.append("- data validation:")
            for r in gen.validation_reports:
                lines.append(
                    f"  - {r.variable_name}: passed={r.passed}, missing={r.missing_rate:.4f}, "
                    f"leakage={r.leakage_check}, reason={r.rejection_reason or ''}"
                )
        analysis = analysis_by_gen.get(gen.generation)
        if analysis is not None:
            lines.extend([
                "- LLM analysis summary:",
                f"  - {getattr(analysis, 'summary', '')}",
            ])
            priorities = getattr(analysis, "next_mutation_priorities", [])
            if priorities:
                lines.append("- next mutation priorities:")
                lines.extend(f"  - {x}" for x in priorities)

    path = output_dir / "evolution_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_evolution_visualizations(
    output_dir: Path,
    generations: list[GenerationResult],
    nodes: dict[str, ModelNode],
    root_evaluation: EvaluationResult | None,
    feature_store,
    analyses: list[object],
    initial_evaluations: list[EvaluationResult] | None = None,
) -> dict[str, str | None]:
    evals = _evaluation_map(generations, root_evaluation, initial_evaluations=initial_evaluations)
    dot = _write_tree_dot(output_dir, nodes, evals)
    tree_png = _draw_tree_png(output_dir, nodes, evals)
    actual_y_png = _draw_actual_y_png(output_dir, feature_store)
    best_y_png = _draw_best_y_prediction_png(output_dir, generations, nodes, feature_store)
    target_return_png = _draw_target_return_prediction_png(output_dir, generations, nodes, feature_store)
    report = _write_evolution_report(output_dir, generations, nodes, evals, analyses)
    manifest = {
        "evolution_tree_dot": str(dot.resolve()),
        "evolution_tree_png": str(tree_png.resolve()) if tree_png else None,
        "actual_y_png": str(actual_y_png.resolve()) if actual_y_png else None,
        "test_y_actual_predicted_relative_error_png": str(best_y_png.resolve()) if best_y_png else None,
        "test_y_actual_vs_predicted_scatter_png": str(target_return_png.resolve()) if target_return_png else None,
        "evolution_report_md": str(report.resolve()),
    }
    write_json(output_dir / "visualization_manifest.json", manifest)
    return manifest

