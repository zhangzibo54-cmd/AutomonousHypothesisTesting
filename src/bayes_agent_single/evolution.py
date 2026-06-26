"""Main Bayesian model-evolution orchestration loop.

This module implements:
- EvolutionRunner: coordinates initialization, LLM/model mutations, data validation, evaluation, posterior updates, and parent selection.
- initialize: build the root node or LLM-proposed initial nodes while respecting the fixed task/horizon.
- run_generation: create self-children and mutated children, validate their data, evaluate valid nodes, and update posterior weights.
- run: execute the full multi-generation experiment and persist artifacts.

Core invariant: mutation may change feature sets and model families, but it must not change the task target or prediction horizon."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .belief_update import update_posterior_weights
from .data_agent import FeatureStore
from .evaluator import evaluate_node
from .llm_explainer import MockLLMExplainer, save_generation_analysis
from .llm_data_planner import REGISTERED_FEATURE_CATALOG
from .llm_mutator import MockLLMMutator
from .rice_data_lake import compact_rice_data_lake_for_prompt
try:
    from .rice_collectors import collect_rice_objective_feature_bundle, collect_rice_fundamental_feature_bundle, OBJECTIVE_RICE_FEATURE_CATALOG
except Exception:
    collect_rice_objective_feature_bundle = None
    collect_rice_fundamental_feature_bundle = None
    OBJECTIVE_RICE_FEATURE_CATALOG = {}
from .source_catalog import candidate_to_dict, discover_source_candidates
from .schemas import (
    EvaluationResult,
    DataRequest,
    GenerationResult,
    LLMGenerationAnalysis,
    ModelNode,
    MutationProposal,
    ValidationReport,
    to_dict,
)
from .utils import unique_keep_order, write_json


class EvolutionRunner:
    """Coordinate one complete Bayesian model-evolution experiment.

    The runner owns the feature store, mutator, explainer, posterior-weight
    state, and output artifacts. Its main loop is staged as:
    propose nodes -> validate data -> evaluate evidence -> update posterior
    weights -> select top-k parents for the next generation.
    """

    def __init__(
        self,
        output_dir: Path,
        horizon: int = 20,
        mutation_count: int = 2,
        top_k: int = 2,
        lambda_complexity: float = 0.2,
        gamma_data_cost: float = 0.1,
        data_mode: str = "mock",
        start: str = "2018-01-01",
        end: str = "2025-12-31",
        mutator: Any | None = None,
        explainer: Any | None = None,
        data_planner: Any | None = None,
        execute_generated_collectors: bool = False,
        task_name: str = "usdjpy",
        score_mode: str = "evidence",
        target_mode: str = "forecast_return",
    ):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.feature_store = FeatureStore(
            output_dir=output_dir,
            horizon=horizon,
            data_mode=data_mode,
            start=start,
            end=end,
            data_planner=data_planner,
            execute_generated_collectors=execute_generated_collectors,
            task_name=task_name,
            target_mode=target_mode,
        )
        self.mutator = mutator or MockLLMMutator()
        self.explainer = explainer or MockLLMExplainer()
        self.horizon = horizon
        self.mutation_count = mutation_count
        self.top_k = top_k
        self.lambda_complexity = lambda_complexity
        self.gamma_data_cost = gamma_data_cost
        self.all_nodes: dict[str, ModelNode] = {}
        self.pending_nodes: dict[str, ModelNode] = {}
        self.parent_nodes: list[ModelNode] = []
        self.generations: list[GenerationResult] = []
        self.generation_analyses: list[LLMGenerationAnalysis] = []
        self.root_evaluation: EvaluationResult | None = None
        self.initial_evaluations: list[EvaluationResult] = []
        self.task_name = task_name
        self.score_mode = score_mode
        self.target_mode = target_mode
        self.task_config = self._task_config(task_name)
        self.task_source_candidates: list[dict[str, object]] = self._load_task_source_candidates()
        if self.task_name == "rice" and data_mode == "real":
            if self.target_mode in {"price_level", "raw_price_level", "next_log_price_level"}:
                self._preload_objective_rice_features()
            else:
                self._preload_task_features()

    def _task_config(self, task_name: str) -> dict[str, object]:
        if task_name == "rice":
            if getattr(self, "target_mode", "forecast_return") in {"price_level", "raw_price_level", "next_log_price_level"}:
                mode = getattr(self, "target_mode", "forecast_return")
                raw_target = mode == "raw_price_level"
                next_log_target = mode == "next_log_price_level"
                return {
                    "task_name": "rice",
                    "task_description": "Japanese rice price-level hypothesis testing using monthly public data",
                    "target_description": "next-month log level of MAFF all-brand average rice relative transaction price, Y_t = log(rice_price_{t+h})" if next_log_target else ("current raw MAFF all-brand average rice relative transaction price, Y_t = rice_price_t (yen per 60kg)" if raw_target else "current log level of MAFF all-brand average rice relative transaction price, Y_t = log(rice_price_t)"),
                    "baseline_feature": "usd_jpy_return_lag1",
                    "baseline_reason": "Objective baseline using one-month-lagged USD/JPY return, not a rice-price-derived variable.",
                    "economic_quant_priors": [
                        "The target is a rice price level rather than a return; in next_log_price_level mode it predicts next-month log rice price.",
                        "Do not use rice_price_momentum, rice_price_level, regional rice price returns, or other variables mechanically computed from rice price as explanatory variables.",
                        "Prefer objective variables that are plausibly exogenous to Japanese rice prices: FX, global commodity prices, energy costs, risk sentiment, equity indexes, and interest-rate proxies.",
                        "Use one-month-lagged variables or explicitly timestamp-valid variables to reduce reverse-causality and future-function leakage.",
                        "Prefer cumulative add_variable mutations under BIC so the tree tests whether objective factors improve explanation of rice price levels.",
                        "A lower BIC is better; posterior model weights are computed deterministically from BIC, not by LLM judgment.",
                    ],
                }
            return {
                "task_name": "rice",
                "task_description": "Japanese rice price forecasting using monthly public data",
                "target_description": "one-month-ahead log change of MAFF all-brand average rice relative transaction price",
                "baseline_feature": "rice_price_momentum",
                "baseline_reason": "Baseline using only lagged MAFF rice price momentum.",
                "economic_quant_priors": [
                    "Rice price momentum can capture short-run persistence in wholesale/relative transaction prices.",
                    "Transaction quantity changes proxy supply-demand tightness; lower quantity can indicate scarcity and upward price pressure.",
                    "Private inventory, dealer sales quantity, contract quantity, and MAFF sales/stock CSVs are key rice supply-demand determinants when timestamped.",
                    "Weather shocks in major rice-producing prefectures and HS1006 rice import quantities/prices are plausible but require careful source parsing.",
                    "Current experiment mode is local-only: choose variables already validated from local rice data lake / MAFF CSV files; do not request FRED, Yahoo, web, or new external data.",
                    "Regional rice price returns and regional price dispersion are local-data-lake proxies for supply/quality shocks.",
                    "For the next few exploratory generations, prefer cumulative add_variable mutations over replacing variables, so the tree can test whether local data-lake variables add explanatory value under BIC.",
                    "Macro/agriculture data must be aligned by available_date, not future observation dates.",
                    "Prefer small linear tests first; avoid using future revised information.",
                ],
            }
        return {
            "task_name": "usdjpy",
            "task_description": "USD/JPY depreciation prediction",
            "target_description": "future log change of USD/JPY over the fixed horizon",
            "baseline_feature": "usd_jpy_momentum",
            "baseline_reason": "Baseline using only lagged USD/JPY momentum.",
            "economic_quant_priors": self._economic_quant_priors(),
        }

    def _registered_feature_catalog_for_task(self) -> dict[str, object]:
        if self.task_name == "rice" and self.target_mode == "price_level":
            return OBJECTIVE_RICE_FEATURE_CATALOG
        if self.task_name == "rice":
            names = [
                "rice_price_momentum",
                "rice_transaction_quantity_change",
                "rice_price_level",
                "hokkaido_rice_price_return",
                "tohoku_rice_price_return",
                "niigata_rice_price_return",
                "kyushu_rice_price_return",
                "regional_rice_price_dispersion_change",
            ]
            return {k: REGISTERED_FEATURE_CATALOG.get(k, {}) for k in names}
        return REGISTERED_FEATURE_CATALOG

    def _load_task_source_candidates(self) -> list[dict[str, object]]:
        if self.task_name != "rice":
            return []
        query_terms = [
            "rice price",
            "rice inventory",
            "rice sales quantity",
            "rice transaction quantity",
            "rice import HS1006",
            "rice weather temperature rainfall",
            "global rice price",
            "米 価格 数量 在庫 販売",
        ]
        try:
            data_lake_catalog = compact_rice_data_lake_for_prompt(self.output_dir, max_entries=55)
            write_json(self.output_dir / "rice_candidate_data_catalog.json", data_lake_catalog)
            return data_lake_catalog
        except Exception as e:
            diagnostic = [{"candidate_id": "rice_source_catalog_error", "description": repr(e)}]
            write_json(self.output_dir / "rice_candidate_data_catalog.json", diagnostic)
            return diagnostic


    def _preload_objective_rice_features(self) -> None:
        """Preload dozens of objective, non-rice-derived candidate variables.

        This supports the hypothesis-testing target Y_t = log(rice_price_t).
        The LLM sees these validated columns in available_feature_catalog and
        should choose among them instead of proposing rice-derived variables.
        """
        if collect_rice_objective_feature_bundle is None:
            self.feature_store.collection_log.append("objective rice feature bundle collector unavailable")
            return
        aligned, catalog, warnings = collect_rice_objective_feature_bundle(
            self.feature_store.start,
            self.feature_store.end,
            self.feature_store.df["date"],
            output_dir=self.output_dir,
            max_features=320,
        )
        fundamental_cols: list[str] = []
        fundamental_catalog: dict[str, object] = {}
        fundamental_warnings: list[str] = []
        if collect_rice_fundamental_feature_bundle is not None:
            f_aligned, f_catalog, f_warnings = collect_rice_fundamental_feature_bundle(
                self.feature_store.start,
                self.feature_store.end,
                self.feature_store.df["date"],
                output_dir=self.output_dir,
            )
            if not f_aligned.empty:
                aligned = aligned.merge(f_aligned, on="date", how="left") if not aligned.empty else f_aligned
                fundamental_cols = [c for c in f_aligned.columns if c != "date"]
                fundamental_catalog = f_catalog
                # Put fundamental/environment variables first in the prompt-facing catalog.
                catalog = {**f_catalog, **catalog}
            fundamental_warnings = f_warnings
            warnings.extend(f_warnings)
        feature_cols = fundamental_cols + [c for c in aligned.columns if c != "date" and c not in fundamental_cols]
        if feature_cols:
            self.feature_store.df = self.feature_store.df.merge(aligned, on="date", how="left")
            self.feature_store.df[feature_cols] = self.feature_store.df[feature_cols].ffill().fillna(0.0)
            self.feature_store.validated_features.update(feature_cols)
            self.feature_store.feature_catalog.update(catalog)
            self.feature_store._write_feature_catalog()
        self.feature_store.collection_log.append(
            f"preloaded {len(feature_cols)} objective non-rice-derived rice hypothesis features"
        )
        self.feature_store.collection_log.append(
            f"added {len(fundamental_cols)} fundamental/environment features"
        )
        for w in warnings[:12]:
            self.feature_store.collection_log.append(f"objective feature warning: {w}")
        write_json(self.output_dir / "preloaded_objective_rice_features.json", {
            "features": feature_cols,
            "fundamental_features": fundamental_cols,
            "fundamental_catalog": fundamental_catalog,
            "catalog": catalog,
            "warnings": warnings,
            "fundamental_warnings": fundamental_warnings,
            "excluded_rice_derived_features": [
                "rice_price_momentum",
                "rice_price_level",
                "hokkaido_rice_price_return",
                "tohoku_rice_price_return",
                "niigata_rice_price_return",
                "kyushu_rice_price_return",
                "regional_rice_price_dispersion_change",
            ],
        })

    def _preload_task_features(self) -> None:
        """Collect local rice-data-lake features before LLM mutation.

        For this rice experiment we intentionally avoid new web downloads during
        evolution.  These variables are extracted from already downloaded MAFF
        CSV/XLSX data lake files, then exposed in available_feature_catalog so
        the LLM chooses among local data columns/features first.
        """
        local_specs = [
            (
                "rice_transaction_quantity_change",
                "MAFF all-brand rice transaction quantity change; local supply-demand tightness proxy.",
                "negative quantity shock may predict positive rice price pressure",
            ),
            (
                "hokkaido_rice_price_return",
                "Hokkaido regional rice price return from local MAFF CSV panel.",
                "positive regional price pressure may lead national rice price changes",
            ),
            (
                "tohoku_rice_price_return",
                "Tohoku regional rice price return from local MAFF CSV panel.",
                "positive regional price pressure may lead national rice price changes",
            ),
            (
                "niigata_rice_price_return",
                "Niigata premium rice region price return from local MAFF CSV panel.",
                "positive premium-region price pressure may lead national rice price changes",
            ),
            (
                "kyushu_rice_price_return",
                "Kyushu regional rice price return from local MAFF CSV panel.",
                "positive regional price pressure may lead national rice price changes",
            ),
            (
                "regional_rice_price_dispersion_change",
                "Change in cross-regional dispersion of local MAFF rice prices.",
                "higher dispersion may indicate regional scarcity or supply fragmentation",
            ),
        ]
        requests = [
            DataRequest(
                variable_name=name,
                economic_meaning=meaning,
                preferred_frequency="monthly",
                required_start_date=self.feature_store.start,
                required_end_date=self.feature_store.end,
                source_candidates=["already downloaded local rice data lake MAFF CSV/XLSX files"],
                transformation="local data lake monthly feature aligned by conservative available_date",
                release_lag_assumption="monthly MAFF data with conservative 30-day availability lag",
                expected_direction=direction,
                leakage_risk="low if aligned by available_date",
            )
            for name, meaning, direction in local_specs
        ]
        reports = self.feature_store.ensure_features(requests)
        write_json(self.output_dir / "preloaded_task_features.json", [to_dict(r) for r in reports])
    def initialize(self) -> None:
        """Create and evaluate the initial/root hypothesis nodes for the task."""
        initial_nodes: list[ModelNode] = []
        validation_reports: list[ValidationReport] = []
        notes: list[str] = []

        baseline_feature = str(self.task_config["baseline_feature"])
        baseline = ModelNode(
            node_id="g0_root_momentum",
            parent_id=None,
            generation=0,
            feature_set=[baseline_feature],
            prior_weight=1.0,
            complexity_cost=1.0,
            data_cost=0.0,
            mutation_type="root",
            llm_reason=str(self.task_config["baseline_reason"]),
            horizon=self.horizon,
        )
        initial_nodes.append(baseline)

        initial_context = {
            "task_name": self.task_config["task_name"],
            "task_description": self.task_config["task_description"],
            "target_description": self.task_config["target_description"],
            "baseline_feature": self.task_config["baseline_feature"],
            "horizon": self.horizon,
            "available_feature_catalog": self.feature_store.feature_catalog,
            "registered_feature_catalog": self._registered_feature_catalog_for_task(),
            "candidate_data_catalog_with_urls_and_columns": self.task_source_candidates,
            "economic_quant_priors": self.task_config["economic_quant_priors"],
            "instruction": (
                "Propose initial forecasting model candidates. Choose variables and model family jointly. "
                "LLM proposes candidates only; data validation, fitting, evidence, and posterior are deterministic."
            ),
        }
        if hasattr(self.mutator, "generate_initial_models"):
            try:
                initial_proposals = self.mutator.generate_initial_models(
                    horizon=self.horizon,
                    count=max(self.top_k, self.mutation_count),
                    context=initial_context,
                )
            except Exception as e:
                initial_proposals = []
                notes.append(f"LLM initial model proposal failed: {e!r}")
            for i, proposal in enumerate(initial_proposals, start=1):
                node = self._proposal_to_initial_node(proposal, sibling_index=i)
                reports = self._validate_node_features(node)
                validation_reports.extend(reports)
                if any(not r.passed for r in reports):
                    node.data_valid = False
                    self.pending_nodes[node.node_id] = node
                    notes.append(f"{node.node_id} moved to pending because initial data validation failed.")
                initial_nodes.append(node)

        evaluations: list[EvaluationResult] = []
        for node in initial_nodes:
            if not node.data_valid:
                continue
            try:
                df = self.feature_store.build_dataset(node.feature_set)
                ev = evaluate_node(node, df)
                evaluations.append(ev)
                if node.node_id == "g0_root_momentum":
                    self.root_evaluation = ev
            except Exception as e:
                node.data_valid = False
                self.pending_nodes[node.node_id] = node
                notes.append(f"{node.node_id} moved to pending because initial evaluation failed: {e!r}")

        prior_sum = sum(max(n.prior_weight, 0.0) for n in initial_nodes if n.data_valid)
        if prior_sum > 0:
            for node in initial_nodes:
                node.prior_weight = node.prior_weight / prior_sum if node.data_valid else 0.0
        update_posterior_weights(initial_nodes, evaluations, score_mode=self.score_mode)

        self.initial_evaluations = evaluations
        for node in initial_nodes:
            self.all_nodes[node.node_id] = node
        self.parent_nodes = sorted(
            [n for n in initial_nodes if n.data_valid and (n.posterior_weight or 0.0) > 0.0],
            key=lambda n: n.posterior_weight or 0.0,
            reverse=True,
        )[: self.top_k]
        if not self.parent_nodes:
            baseline.posterior_weight = 1.0
            self.parent_nodes = [baseline]

        write_json(
            self.output_dir / "initial_generation.json",
            {
                "candidates": [to_dict(n) for n in initial_nodes],
                "evaluations": [to_dict(e) for e in evaluations],
                "validation_reports": [to_dict(r) for r in validation_reports],
                "selected_parent_ids": [n.node_id for n in self.parent_nodes],
                "notes": notes,
            },
        )
        write_json(self.output_dir / "root_evaluation.json", to_dict(self.root_evaluation) if self.root_evaluation else None)

    def _proposal_to_initial_node(self, proposal: MutationProposal, sibling_index: int) -> ModelNode:
        features = unique_keep_order(proposal.new_features)
        prior = max(proposal.search_weight, 1e-12)
        prior *= pow(2.718281828, -self.lambda_complexity * proposal.complexity_delta - self.gamma_data_cost * proposal.data_cost_delta)
        return ModelNode(
            node_id=f"g0_llm_initial_mut{sibling_index}_{proposal.mutation_type}",
            parent_id=None,
            generation=0,
            feature_set=features,
            model_family=proposal.model_family,
            target_type="regression",
            horizon=self.horizon,
            likelihood=proposal.likelihood,
            prior_weight=prior,
            complexity_cost=proposal.complexity_delta,
            data_cost=proposal.data_cost_delta,
            mutation_type=f"llm_initial_{proposal.mutation_type}",
            llm_reason=proposal.economic_reason,
            data_requests=proposal.data_requests,
            data_valid=proposal.fixed_horizon_check and proposal.probabilistic_model_check,
        )

    def _validate_node_features(self, node: ModelNode) -> list[ValidationReport]:
        """Collect/derive all features required by one node and return audits.

        This is the local gate between LLM proposals and model evaluation: a
        node can only be evaluated if every requested or implied feature passes
        the FeatureStore validation rules.
        """
        reports = self.feature_store.ensure_features(node.data_requests)
        derived_reports = self.feature_store.ensure_derived_features(node.feature_set)
        reports.extend(derived_reports)
        return reports

    def _self_child(self, parent: ModelNode, generation: int) -> ModelNode:
        return ModelNode(
            node_id=f"g{generation}_{parent.node_id}_self",
            parent_id=parent.node_id,
            generation=generation,
            feature_set=list(parent.feature_set),
            model_family=parent.model_family,
            target_type=parent.target_type,
            horizon=parent.horizon,
            likelihood=parent.likelihood,
            prior_weight=max(parent.posterior_weight if parent.posterior_weight is not None else parent.prior_weight, 1e-12),
            complexity_cost=parent.complexity_cost,
            data_cost=parent.data_cost,
            mutation_type="self_child",
            llm_reason="Preserve parent model unchanged.",
            data_requests=[],
            data_valid=True,
        )

    def _proposal_to_node(self, parent: ModelNode, proposal: MutationProposal, generation: int, sibling_index: int) -> ModelNode:
        features = unique_keep_order([f for f in parent.feature_set if f not in proposal.removed_features] + proposal.new_features)
        parent_weight = max(parent.posterior_weight if parent.posterior_weight is not None else parent.prior_weight, 1e-12)
        prior = parent_weight * proposal.search_weight
        prior *= pow(2.718281828, -self.lambda_complexity * proposal.complexity_delta - self.gamma_data_cost * proposal.data_cost_delta)
        return ModelNode(
            node_id=f"g{generation}_{parent.node_id}_mut{sibling_index}_{proposal.mutation_type}",
            parent_id=parent.node_id,
            generation=generation,
            feature_set=features,
            model_family=proposal.model_family,
            target_type=parent.target_type,
            horizon=parent.horizon,
            likelihood=proposal.likelihood,
            prior_weight=prior,
            complexity_cost=parent.complexity_cost + proposal.complexity_delta,
            data_cost=parent.data_cost + proposal.data_cost_delta,
            mutation_type=proposal.mutation_type,
            llm_reason=proposal.economic_reason,
            data_requests=proposal.data_requests,
            data_valid=proposal.fixed_horizon_check and proposal.probabilistic_model_check,
        )

    def _fresh_proposal_to_node(self, proposal: MutationProposal, generation: int, sibling_index: int) -> ModelNode:
        features = unique_keep_order(proposal.new_features)
        prior = max(proposal.search_weight, 1e-12)
        prior *= pow(2.718281828, -self.lambda_complexity * proposal.complexity_delta - self.gamma_data_cost * proposal.data_cost_delta)
        return ModelNode(
            node_id=f"g{generation}_fresh_mut{sibling_index}_{proposal.mutation_type}",
            parent_id=None,
            generation=generation,
            feature_set=features,
            model_family=proposal.model_family,
            target_type="regression",
            horizon=self.horizon,
            likelihood=proposal.likelihood,
            prior_weight=prior,
            complexity_cost=proposal.complexity_delta,
            data_cost=proposal.data_cost_delta,
            mutation_type=f"fresh_{proposal.mutation_type}",
            llm_reason=proposal.economic_reason,
            data_requests=proposal.data_requests,
            data_valid=proposal.fixed_horizon_check and proposal.probabilistic_model_check,
        )

    def _economic_quant_priors(self) -> list[str]:
        """Stable domain prior used only to guide mutation proposals.

        This list is not used in posterior computation. It is a prompt-side prior
        that nudges the LLM toward falsifiable USD/JPY channels rather than
        arbitrary story variables.
        """
        return [
            "US-Japan nominal/real rate spread and carry incentives are core USD/JPY channels.",
            "Fed-vs-BOJ policy divergence can matter, but policy variables need timestamped availability.",
            "Broad USD strength can explain USD/JPY beyond Japan-specific variables.",
            "Risk sentiment is nonlinear/ambiguous: JPY and USD can both act as safe-haven currencies.",
            "Japan terms of trade and energy import costs can pressure JPY, especially when oil shocks are large.",
            "Current-account, trade-flow, and intervention proxies can matter but often have release lags.",
            "Macro releases must be lagged by available_date, not observation_date, to avoid look-ahead leakage.",
            "Prefer incremental, testable mutations and compare by evidence/BIC plus walk-forward diagnostics.",
        ]

    def _build_mutation_context(self, generation: int, parent: ModelNode) -> dict[str, object]:
        """Build auditable feedback for the mutator.

        The context gives the LLM access to previous statistical results and LLM
        explanations, but the LLM still only proposes candidate mutations. The
        evidence and posterior update remain deterministic/statistical.
        """
        context: dict[str, object] = {
            "task_name": self.task_config["task_name"],
            "task_description": self.task_config["task_description"],
            "target_description": self.task_config["target_description"],
            "baseline_feature": self.task_config["baseline_feature"],
            "current_generation": generation,
            "parent_for_mutation": to_dict(parent),
            "available_feature_catalog": self.feature_store.feature_catalog,
            "registered_feature_catalog": self._registered_feature_catalog_for_task(),
            "candidate_data_catalog_with_urls_and_columns": self.task_source_candidates,
            "economic_quant_priors": self.task_config["economic_quant_priors"],
            "feedback_usage_rules": [
                "Use previous model evidence only to propose better next tests.",
                "Do not compute, alter, or reinterpret posterior weights as final truth.",
                "Prefer economically interpretable and timestamp-valid variables.",
                "Avoid repeating rejected or leakage-prone variables unless proposing a data-repair mutation.",
                "Use available_feature_catalog to avoid redundant data collection and to design lags/interactions/nonlinearities.",
                "New data is allowed when it tests a clear economic hypothesis, but the DataRequest must include plausible source candidates and time-axis assumptions.",
            ],
        }

        if self.root_evaluation is not None and not self.generations:
            context["root_evaluation"] = to_dict(self.root_evaluation)

        if self.generations:
            prev = self.generations[-1]
            eval_by_id = {e.node_id: e for e in prev.evaluations}
            ranked_candidates = sorted(prev.candidates, key=lambda n: n.posterior_weight or 0.0, reverse=True)
            context["previous_generation"] = {
                "generation": prev.generation,
                "selected_parent_ids": prev.selected_parent_ids,
                "candidate_summary": [
                    {
                        "node_id": n.node_id,
                        "features": n.feature_set,
                        "mutation_type": n.mutation_type,
                        "data_valid": n.data_valid,
                        "prior_weight": n.prior_weight,
                        "posterior_weight": n.posterior_weight,
                        "llm_reason": n.llm_reason,
                        "evaluation": to_dict(eval_by_id[n.node_id]) if n.node_id in eval_by_id else None,
                    }
                    for n in ranked_candidates[:8]
                ],
                "validation_reports": [to_dict(r) for r in prev.validation_reports],
                "notes": prev.notes,
            }

        if self.generation_analyses:
            context["previous_llm_analysis"] = to_dict(self.generation_analyses[-1])

        if self.pending_nodes:
            context["pending_nodes"] = [
                {
                    "node_id": n.node_id,
                    "features": n.feature_set,
                    "data_requests": [to_dict(r) for r in n.data_requests],
                    "llm_reason": n.llm_reason,
                }
                for n in list(self.pending_nodes.values())[-8:]
            ]

        return context

    def _save_mutation_context(self, generation: int, parent: ModelNode, context: dict[str, object]) -> None:
        safe_parent_id = parent.node_id.replace("/", "_").replace("\\", "_")
        out_dir = self.output_dir / "mutation_contexts"
        out_dir.mkdir(parents=True, exist_ok=True)
        write_json(out_dir / f"generation_{generation}_{safe_parent_id}.json", context)

    def run_generation(self, generation: int) -> GenerationResult:
        """Run one generation of mutation, validation, evaluation, and selection."""
        candidates: list[ModelNode] = []
        validation_reports: list[ValidationReport] = []
        notes: list[str] = []

        for parent in self.parent_nodes:
            candidates.append(self._self_child(parent, generation))
            mutation_context = self._build_mutation_context(generation, parent)
            self._save_mutation_context(generation, parent, mutation_context)
            try:
                proposals = self.mutator.generate_mutations(
                    parent,
                    generation,
                    count=self.mutation_count,
                    context=mutation_context,
                )
            except TypeError:
                # Backward compatibility for a custom mutator with the old interface.
                proposals = self.mutator.generate_mutations(parent, generation, count=self.mutation_count)
            for i, proposal in enumerate(proposals, start=1):
                child = self._proposal_to_node(parent, proposal, generation, i)
                # Important rule: collect data only for requested variables that are missing.
                reports = self._validate_node_features(child)
                validation_reports.extend(reports)
                if any(not r.passed for r in reports):
                    child.data_valid = False
                    self.pending_nodes[child.node_id] = child
                    notes.append(f"{child.node_id} moved to pending because data validation failed.")
                candidates.append(child)

        # Add one or more globally fresh model+variable proposals each generation.
        # These are not children of a specific parent; they compete in the same
        # deterministic data-validation/evaluation/posterior update as local mutations.
        if hasattr(self.mutator, "generate_fresh_model_proposals"):
            fresh_context = {
                "task_name": self.task_config["task_name"],
                "task_description": self.task_config["task_description"],
                "target_description": self.task_config["target_description"],
                "baseline_feature": self.task_config["baseline_feature"],
                "horizon": self.horizon,
                "current_generation": generation,
                "current_parents": [to_dict(n) for n in self.parent_nodes],
                "available_feature_catalog": self.feature_store.feature_catalog,
                "registered_feature_catalog": self._registered_feature_catalog_for_task(),
                "candidate_data_catalog_with_urls_and_columns": self.task_source_candidates,
                "economic_quant_priors": self.task_config["economic_quant_priors"],
            }
            if self.generations:
                prev = self.generations[-1]
                eval_by_id = {e.node_id: e for e in prev.evaluations}
                fresh_context["previous_generation"] = {
                    "generation": prev.generation,
                    "selected_parent_ids": prev.selected_parent_ids,
                    "candidate_summary": [
                        {
                            "node_id": n.node_id,
                            "features": n.feature_set,
                            "model_family": n.model_family,
                            "posterior_weight": n.posterior_weight,
                            "evaluation": to_dict(eval_by_id[n.node_id]) if n.node_id in eval_by_id else None,
                        }
                        for n in sorted(prev.candidates, key=lambda x: x.posterior_weight or 0.0, reverse=True)[:8]
                    ],
                }
            try:
                fresh_proposals = self.mutator.generate_fresh_model_proposals(
                    generation=generation,
                    count=1,
                    context=fresh_context,
                )
            except Exception as e:
                fresh_proposals = []
                notes.append(f"fresh global proposal failed: {e!r}")
            for i, proposal in enumerate(fresh_proposals, start=1):
                fresh = self._fresh_proposal_to_node(proposal, generation, i)
                reports = self._validate_node_features(fresh)
                validation_reports.extend(reports)
                if any(not r.passed for r in reports):
                    fresh.data_valid = False
                    self.pending_nodes[fresh.node_id] = fresh
                    notes.append(f"{fresh.node_id} moved to pending because fresh proposal data validation failed.")
                candidates.append(fresh)

        # Normalize child priors before evidence update.
        prior_sum = sum(max(c.prior_weight, 0.0) for c in candidates if c.data_valid)
        if prior_sum > 0:
            for c in candidates:
                c.prior_weight = c.prior_weight / prior_sum if c.data_valid else 0.0

        evaluations: list[EvaluationResult] = []
        for node in candidates:
            if not node.data_valid:
                continue
            try:
                df = self.feature_store.build_dataset(node.feature_set)
                evaluations.append(evaluate_node(node, df))
            except Exception as e:
                node.data_valid = False
                self.pending_nodes[node.node_id] = node
                notes.append(f"{node.node_id} moved to pending because evaluation failed: {e!r}")

        update_posterior_weights(candidates, evaluations, score_mode=self.score_mode)
        candidates_sorted = sorted(
            [n for n in candidates if n.data_valid and (n.posterior_weight or 0.0) > 0.0],
            key=lambda n: n.posterior_weight or 0.0,
            reverse=True,
        )
        self.parent_nodes = candidates_sorted[: self.top_k]
        for n in candidates:
            self.all_nodes[n.node_id] = n

        result = GenerationResult(
            generation=generation,
            candidates=candidates,
            evaluations=evaluations,
            validation_reports=validation_reports,
            selected_parent_ids=[n.node_id for n in self.parent_nodes],
            notes=notes,
        )
        self.generations.append(result)
        analysis = self.explainer.analyze_generation(result)
        self.generation_analyses.append(analysis)
        save_generation_analysis(self.output_dir, analysis)
        write_json(self.output_dir / f"generation_{generation}.json", to_dict(result))
        write_json(self.output_dir / "all_nodes.json", {k: to_dict(v) for k, v in self.all_nodes.items()})
        write_json(self.output_dir / "pending_nodes.json", {k: to_dict(v) for k, v in self.pending_nodes.items()})
        return result

    def run(self, generations: int = 2) -> list[GenerationResult]:
        """Run initialization plus ``generations`` evolution steps."""
        self.initialize()
        for g in range(1, generations + 1):
            self.run_generation(g)
        return self.generations

