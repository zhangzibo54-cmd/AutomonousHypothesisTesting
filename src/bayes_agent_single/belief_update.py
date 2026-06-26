"""Bayesian posterior-weight update utilities.

This module implements:
- update_posterior_weights: convert each evaluated node's log evidence plus log prior into normalized posterior weights.

The function is intentionally separated from LLM mutation logic: LLMs propose hypotheses, while this module performs the deterministic Bayesian reweighting step."""

from __future__ import annotations

import math

from .schemas import EvaluationResult, ModelNode
from .utils import stable_softmax_log


def update_posterior_weights(
    nodes: list[ModelNode],
    evaluations: list[EvaluationResult],
    score_mode: str = "evidence",
) -> None:
    """Normalize posterior model weights from priors and deterministic scores.

    For every data-valid node, this function computes
    log(prior_weight) + log_evidence_score, applies a numerically stable
    softmax, and writes the result back to ``node.posterior_weight``.
    Invalid or unevaluated nodes receive posterior weight 0.
    """
    if score_mode == "bic":
        # BIC approximates -2 log marginal likelihood, so -0.5 * BIC is the
        # comparable log-evidence score for posterior model weights.
        score_by_id = {e.node_id: -0.5 * e.bic for e in evaluations}
    else:
        score_by_id = {e.node_id: e.evidence_score for e in evaluations}
    log_values = []
    valid_nodes = []
    for node in nodes:
        if not node.data_valid or node.node_id not in score_by_id:
            node.posterior_weight = 0.0
            continue
        prior = max(node.prior_weight, 1e-300)
        log_values.append(math.log(prior) + score_by_id[node.node_id])
        valid_nodes.append(node)
    weights = stable_softmax_log(log_values)
    for node, w in zip(valid_nodes, weights):
        node.posterior_weight = w
