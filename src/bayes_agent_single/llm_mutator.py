"""LLM and mock mutation generators for model evolution.

This module implements:
- MockLLMMutator: deterministic mutation proposals for offline tests.
- OpenAILLMMutator.generate_mutations: ask an LLM for structured, testable child-node mutations.
- OpenAILLMMutator.generate_initial_models / generate_fresh_model_proposals: optional LLM-driven initialization and fresh hypotheses.
- Prompt-compaction helpers that keep prior evaluations, feature catalogs, and validation feedback small enough for LLM context.

Mutators only propose experiments; posterior weights are computed later by evaluator.py and belief_update.py."""

from __future__ import annotations

import json
import os
from typing import Any

from .schemas import DataRequest, ModelNode, MutationProposal

ALLOWED_MODEL_FAMILIES = {
    "linear_gaussian",
    "ridge_gaussian",
    "quadratic_gaussian",
    "interaction_gaussian",
}


MAX_CONTEXT_CHARS = 14000


def _round_float(x: Any, ndigits: int = 6) -> Any:
    if isinstance(x, float):
        return round(x, ndigits)
    return x


def _compact_evaluation(ev: dict[str, Any] | None) -> dict[str, Any] | None:
    if not ev:
        return None
    keep = [
        "node_id",
        "n_obs",
        "parameter_count",
        "bic",
        "evidence_score",
        "train_rmse",
        "walk_forward_rmse",
        "train_test_gap",
        "walk_forward_log_predictive_likelihood",
        "walk_forward_chi2_p_value",
        "warnings",
    ]
    return {k: _round_float(ev.get(k)) for k in keep if k in ev}


def _compact_feature_catalog(catalog: dict[str, Any], max_features: int = 90) -> dict[str, Any]:
    compact: dict[str, Any] = {}
    for name, item in list((catalog or {}).items())[:max_features]:
        if not isinstance(item, dict):
            compact[name] = item
            continue
        compact[name] = {
            k: item.get(k)
            for k in [
                "description",
                "economic_meaning",
                "source",
                "frequency",
                "coverage_start",
                "coverage_end",
                "transformation",
                "missing_rate",
                "leakage_check",
                "time_axis_check",
                "validation_passed",
                "rejection_reason",
            ]
            if k in item
        }
    return compact


def _compact_context_for_prompt(context: dict[str, Any] | None) -> dict[str, Any]:
    """Keep LLM feedback useful but bounded under TPM limits for long runs."""
    if not context:
        return {}
    out: dict[str, Any] = {}
    for key in [
        "task_name",
        "task_description",
        "target_description",
        "baseline_feature",
        "horizon",
        "current_generation",
        "initial_model_mode",
        "fresh_global_proposal_mode",
        "instruction",
        "economic_quant_priors",
        "feedback_usage_rules",
    ]:
        if key in context:
            out[key] = context[key]
    if "available_feature_catalog" in context:
        out["available_feature_names"] = list((context.get("available_feature_catalog") or {}).keys())[:360]
        out["available_feature_catalog"] = _compact_feature_catalog(context["available_feature_catalog"])
    if "registered_feature_catalog" in context:
        out["registered_feature_names"] = list((context.get("registered_feature_catalog") or {}).keys())[:360]
        out["registered_feature_catalog"] = _compact_feature_catalog(context["registered_feature_catalog"])
    if "candidate_data_catalog_with_urls_and_columns" in context:
        compact_candidates = []
        for c in (context.get("candidate_data_catalog_with_urls_and_columns") or [])[:35]:
            if not isinstance(c, dict):
                continue
            compact_candidates.append({
                "candidate_id": c.get("candidate_id"),
                "source_site": c.get("source_site"),
                "title": c.get("title"),
                "url": c.get("url"),
                "resource_name": c.get("resource_name"),
                "resource_format": c.get("resource_format"),
                "description": str(c.get("description", ""))[:800],
            })
        out["candidate_data_catalog_with_urls_and_columns"] = compact_candidates
    if "parent_for_mutation" in context:
        p = context["parent_for_mutation"]
        if isinstance(p, dict):
            out["parent_for_mutation"] = {
                k: p.get(k)
                for k in ["node_id", "generation", "feature_set", "model_family", "posterior_weight", "mutation_type", "llm_reason"]
                if k in p
            }
    if "current_parents" in context:
        out["current_parents"] = [
            {
                k: n.get(k)
                for k in ["node_id", "feature_set", "model_family", "posterior_weight", "mutation_type"]
                if k in n
            }
            for n in (context.get("current_parents") or [])[:5]
            if isinstance(n, dict)
        ]
    if "root_evaluation" in context:
        out["root_evaluation"] = _compact_evaluation(context.get("root_evaluation"))
    if "previous_generation" in context and isinstance(context["previous_generation"], dict):
        prev = context["previous_generation"]
        out["previous_generation"] = {
            "generation": prev.get("generation"),
            "selected_parent_ids": prev.get("selected_parent_ids"),
            "candidate_summary": [],
            "notes": (prev.get("notes") or [])[:8],
        }
        for n in (prev.get("candidate_summary") or [])[:8]:
            if not isinstance(n, dict):
                continue
            out["previous_generation"]["candidate_summary"].append({
                "node_id": n.get("node_id"),
                "features": n.get("features"),
                "model_family": n.get("model_family"),
                "mutation_type": n.get("mutation_type"),
                "data_valid": n.get("data_valid"),
                "posterior_weight": _round_float(n.get("posterior_weight")),
                "llm_reason": str(n.get("llm_reason", ""))[:500],
                "evaluation": _compact_evaluation(n.get("evaluation")),
            })
        out["previous_generation"]["validation_reports"] = [
            {
                "variable_name": r.get("variable_name"),
                "passed": r.get("passed"),
                "source": str(r.get("source", ""))[:200],
                "missing_rate": _round_float(r.get("missing_rate")),
                "rejection_reason": r.get("rejection_reason"),
                "warnings": (r.get("warnings") or [])[:3],
            }
            for r in (prev.get("validation_reports") or [])[:12]
            if isinstance(r, dict)
        ]
    if "previous_llm_analysis" in context:
        analysis = context["previous_llm_analysis"]
        if isinstance(analysis, dict):
            out["previous_llm_analysis"] = {
                k: analysis.get(k)
                for k in ["summary", "next_mutation_priorities", "cautions"]
                if k in analysis
            }
    if "pending_nodes" in context:
        out["pending_nodes"] = [
            {
                "node_id": n.get("node_id"),
                "features": n.get("features"),
                "llm_reason": str(n.get("llm_reason", ""))[:300],
                "data_requests": [
                    {
                        "variable_name": r.get("variable_name"),
                        "economic_meaning": str(r.get("economic_meaning", ""))[:200],
                    }
                    for r in (n.get("data_requests") or [])[:3]
                    if isinstance(r, dict)
                ],
            }
            for n in (context.get("pending_nodes") or [])[-6:]
            if isinstance(n, dict)
        ]
    return out


class MockLLMMutator:
    """Deterministic mock LLM. It proposes mutations but never computes posterior weights."""

    def generate_mutations(
        self,
        parent: ModelNode,
        generation: int,
        count: int = 2,
        context: dict[str, Any] | None = None,
    ) -> list[MutationProposal]:
        proposals: list[MutationProposal] = []
        existing = set(parent.feature_set)
        templates = [
            (
                "add_rate_spread",
                "us_jp_rate_spread",
                "US-Japan interest-rate spread captures carry incentives and monetary-policy divergence.",
                "positive: wider US-Japan spread should predict yen depreciation",
                1.0,
                0.5,
                0.55,
            ),
            (
                "add_oil_return",
                "oil_return",
                "Oil-price pressure can worsen Japan import terms and affect yen risk.",
                "ambiguous/negative depending on import-cost and risk channel",
                1.0,
                0.5,
                0.35,
            ),
            (
                "add_dxy_return",
                "dxy_return",
                "Broad dollar strength may explain USD/JPY beyond Japan-specific variables.",
                "positive: stronger dollar should raise USD/JPY",
                1.0,
                0.5,
                0.40,
            ),
            (
                "add_vix_change",
                "vix_change",
                "Risk-off regimes can affect safe-haven flows and yen behavior.",
                "ambiguous: yen can strengthen as safe haven but USD can also dominate",
                1.0,
                0.5,
                0.30,
            ),
        ]
        idx = 0
        for mutation_type, feature, reason, effect, dc, cost, q in templates:
            if feature in existing:
                continue
            req = DataRequest(
                variable_name=feature,
                economic_meaning=reason,
                source_candidates=["FRED/yfinance/official market data; mock collector in smoke test"],
                transformation="aligned daily feature, no future values",
                expected_direction=effect,
                leakage_risk="low for market data if timestamped at or before t",
            )
            proposals.append(MutationProposal(
                parent_id=parent.node_id,
                mutation_type=mutation_type,
                new_features=[feature],
                removed_features=[],
                model_family="linear_gaussian",
                likelihood="Gaussian",
                economic_reason=reason,
                expected_effect=effect,
                complexity_delta=dc,
                data_cost_delta=cost,
                search_weight=q,
                data_requests=[req],
            ))
            idx += 1
            if idx >= count:
                break
        return proposals


class OpenAILLMMutator:
    """Real LLM mutation generator using an OpenAI-compatible API.

    It only proposes structured child nodes. It does not fit models and does not
    update posterior weights.
    """

    def __init__(self, model: str = "gpt-4o-mini", base_url: str | None = None):
        try:
            from openai import OpenAI
        except Exception as e:
            raise RuntimeError("openai package is not installed. Run: pip install openai") from e
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set in the environment")
        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=base_url or os.environ.get("OPENAI_BASE_URL") or None)

    def generate_mutations(
        self,
        parent: ModelNode,
        generation: int,
        count: int = 2,
        context: dict[str, Any] | None = None,
    ) -> list[MutationProposal]:
        prompt = self._build_prompt(parent, generation, count, context=context)
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You propose statistically testable model mutations for a Bayesian model-evolution agent. "
                        "Use previous evidence and diagnostics only as context for proposing better tests; never compute "
                        "or override posterior weights. Favor economically and quantitatively plausible task-specific channels. "
                        "Output JSON only."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.4,
            response_format={"type": "json_object"},
        )
        text = resp.choices[0].message.content or "{}"
        payload = json.loads(text)
        raw_mutations = payload.get("mutations", [])[:count]
        out: list[MutationProposal] = []
        for item in raw_mutations:
            # Hard safety gates for the single-tree setup.
            if item.get("fixed_horizon_check") is False or item.get("probabilistic_model_check") is False:
                continue
            reqs = [DataRequest(**r) for r in item.get("data_requests", [])]
            model_family = str(item.get("model_family", parent.model_family))
            if model_family not in ALLOWED_MODEL_FAMILIES:
                model_family = "linear_gaussian"
            out.append(MutationProposal(
                parent_id=parent.node_id,
                mutation_type=str(item.get("mutation_type", "llm_mutation")),
                new_features=list(item.get("new_features", [])),
                removed_features=list(item.get("removed_features", [])),
                model_family=model_family,
                likelihood=str(item.get("likelihood", "Gaussian")),
                economic_reason=str(item.get("economic_reason", "")),
                expected_effect=str(item.get("expected_effect", "unknown")),
                complexity_delta=float(item.get("complexity_delta", 1.0)),
                data_cost_delta=float(item.get("data_cost_delta", 1.0)),
                search_weight=float(item.get("search_weight", 0.5)),
                data_requests=reqs,
                fixed_horizon_check=bool(item.get("fixed_horizon_check", True)),
                probabilistic_model_check=bool(item.get("probabilistic_model_check", True)),
            ))
        return out

    def generate_initial_models(
        self,
        horizon: int,
        count: int = 3,
        context: dict[str, Any] | None = None,
    ) -> list[MutationProposal]:
        """Ask the LLM to propose initial model + variable sets.

        The returned objects are still MutationProposal for code reuse, but they
        are interpreted by EvolutionRunner as generation-0 root candidates rather
        than children of an existing empirical parent.
        """
        seed = ModelNode(
            node_id="g0_llm_initial_seed",
            parent_id=None,
            generation=0,
            feature_set=[],
            horizon=horizon,
            mutation_type="llm_initial_seed",
            llm_reason="Artificial seed for LLM initial model proposals.",
        )
        prompt_context = dict(context or {})
        prompt_context["initial_model_mode"] = True
        prompt_context["instruction"] = (
            "Propose complete initial model candidates, not small local mutations. "
            "Each proposal should include all features needed for the candidate."
        )
        return self.generate_mutations(seed, generation=0, count=count, context=prompt_context)

    def generate_fresh_model_proposals(
        self,
        generation: int,
        count: int = 1,
        context: dict[str, Any] | None = None,
    ) -> list[MutationProposal]:
        """Ask the LLM for globally fresh model + variable proposals each round."""
        seed = ModelNode(
            node_id=f"g{generation}_fresh_seed",
            parent_id=None,
            generation=generation,
            feature_set=[],
            horizon=int((context or {}).get("horizon", 20)),
            mutation_type="fresh_seed",
            llm_reason="Artificial seed for fresh global model-variable proposals.",
        )
        prompt_context = dict(context or {})
        prompt_context["fresh_global_proposal_mode"] = True
        prompt_context["instruction"] = (
            "Propose a fresh complete model+variable candidate that is not merely a self-copy "
            "of the current parents. It should participate in this generation's deterministic evaluation."
        )
        return self.generate_mutations(seed, generation=generation, count=count, context=prompt_context)

    def _build_prompt(
        self,
        parent: ModelNode,
        generation: int,
        count: int,
        context: dict[str, Any] | None = None,
    ) -> str:
        compact_context = _compact_context_for_prompt(context)
        context_json = json.dumps(compact_context, ensure_ascii=False, separators=(",", ":"))
        if len(context_json) > MAX_CONTEXT_CHARS:
            context_json = context_json[:MAX_CONTEXT_CHARS] + "...TRUNCATED_TO_AVOID_TPM_LIMIT"
        task_description = compact_context.get("task_description", "USD/JPY depreciation prediction")
        target_description = compact_context.get("target_description", "fixed target")
        economic_priors = compact_context.get("economic_quant_priors") or [
            "Prefer small, falsifiable, timestamp-valid variables.",
            "Avoid future information and variables without collection paths.",
        ]
        return f"""
We are evolving single-hypothesis nodes for this task: {task_description}.
Each node must be one fixed feature set + one fixed probabilistic model family.
The tree has a fixed horizon and fixed target; do not change them.
Target: {target_description}

Parent node:
- node_id: {parent.node_id}
- generation: {generation}
- horizon: {parent.horizon}
- target_type: {parent.target_type}
- model_family: {parent.model_family}
- current_features: {parent.feature_set}

Previous-generation feedback context:
{context_json}

How to use the feedback context:
- Treat posterior weights, BIC/evidence, generalization RMSE, train-test gap, residual warnings,
  data validation reports, and previous LLM analysis as empirical feedback.
- Read available_feature_names and available_feature_catalog before proposing new variables. It tells you which features
  are already collected, their source, frequency, coverage, missing rate, leakage checks,
  time-axis checks, and transformation.
- Read registered_feature_catalog as variables that can be collected by deterministic
  registered collectors if requested in data_requests.
- For rice tasks, read candidate_data_catalog_with_urls_and_columns before proposing a
  new variable. It contains real websites, URLs, and sometimes observed CSV columns that
  the data planner can use to generate collector code.
- If a feature improved evidence and did not create a large train-test gap, exploit it by testing
  one adjacent, economically interpretable variable, lag, or interaction.
- If a feature worsened evidence, produced high missingness, had leakage risk, or became pending,
  avoid repeating the same request unless the mutation is explicitly a data-repair mutation.
- If train RMSE improves but generalization RMSE worsens, prefer simplification, lagging,
  robustness checks, or a regime/interaction feature rather than simply adding more variables.
- Your mutation proposal only changes the next experiment; posterior updating is still done later
  by statistical code from BIC/evidence, not by your judgment.

Economic and quant-domain constraints:
- Use these task-specific priors/channels when available: {economic_priors}
- State the expected sign or ambiguity in the context of the current target.
- Prefer features available before or at prediction date t. For macro releases, include explicit
  release lag or available_date assumptions. Never use revisions, future realized returns, future
  central-bank decisions, or any variable whose timestamp is after the prediction date.
- Prefer small, falsifiable changes: usually one new variable, one lag, one interaction, or one
  simplification per mutation. Avoid story-only variables that cannot be collected and validated.
- Do not avoid new data categorically. If the current feature catalog is insufficient to test an
  important economic channel, propose a new DataRequest with concrete source candidates and
  a strict no-lookahead/release-lag assumption.
- Exception: if the feedback context says this is a local-only data-lake experiment, do not
  request new web/external data. Choose only from available_feature_catalog or
  registered_feature_catalog.
- In local-only rice data-lake experiments, bias toward cumulative add_variable
  mutations from validated local features. Avoid replacing or simplifying unless the
  parent already has severe overfitting/validation problems. Prefer testing whether
  transaction quantity, regional price returns, and regional price dispersion add
  explanatory value under BIC.
- Use lower search_weight or higher data_cost_delta for high-latency, hard-to-validate, or
  leakage-prone macro/proprietary data. Use higher search_weight only when the proposal is both
  economically plausible and directly motivated by prior empirical feedback.

Generate exactly {count} mutation proposals. Allowed mutations:
- add_variable
- add_lag
- add_interaction
- add_nonlinearity_as_feature
- change_model_family
- simplify_model

Special modes:
- If initial_model_mode is true, each proposal is a complete initial candidate. Put the
  full feature set in new_features, use removed_features=[], and choose the model_family
  jointly with the variables.
- If fresh_global_proposal_mode is true, each proposal is a complete fresh candidate for
  the current generation. It may reuse validated features from the catalog and may request
  one important new variable, but it should not merely copy the current highest-posterior node.

Allowed model_family values:
- linear_gaussian: ordinary least squares Gaussian likelihood.
- ridge_gaussian: ridge-regularized Gaussian model with deterministic alpha=1.0 and effective-df BIC.
- quadratic_gaussian: OLS Gaussian model on raw features plus squared terms.
- interaction_gaussian: OLS Gaussian model on raw features plus pairwise interactions.

Keep likelihood as Gaussian. You may change model_family only when this is a small,
testable mutation motivated by prior diagnostics. If the parent has very few observations
or overfitting warnings, prefer ridge_gaussian or simplify_model. If prior evidence
supports two economically related variables, interaction_gaussian can be tested.

If a new feature is required, include a data request. If no new data is required,
use an empty data_requests list.

Return JSON only in this exact shape:
{{
  "mutations": [
    {{
      "mutation_type": "add_variable",
      "new_features": ["feature_name_snake_case"],
      "removed_features": [],
      "model_family": "linear_gaussian | ridge_gaussian | quadratic_gaussian | interaction_gaussian",
      "likelihood": "Gaussian",
      "economic_reason": "why this variable may matter for the current forecasting target",
      "expected_effect": "expected sign or ambiguity",
      "complexity_delta": 1.0,
      "data_cost_delta": 1.0,
      "search_weight": 0.5,
      "fixed_horizon_check": true,
      "probabilistic_model_check": true,
      "data_requests": [
        {{
          "variable_name": "feature_name_snake_case",
          "economic_meaning": "meaning",
          "preferred_frequency": "daily/monthly",
          "required_start_date": "2018-01-01",
          "required_end_date": "2025-12-31",
          "source_candidates": ["official or market data source"],
          "transformation": "exact transform using only information available at time t",
          "release_lag_assumption": "market same-day or macro conservative lag",
          "expected_direction": "sign/ambiguous",
          "leakage_risk": "low/medium/high with reason",
          "validation_requirements": ["timestamp exists", "coverage sufficient", "no look-ahead leakage"]
        }}
      ]
    }}
  ]
}}
""".strip()

