"""Higher-level research-strategy loop built on top of node evaluation.

This module implements:
- ResearchPlan / ResearchExperiment: structured strategy objects for batches of candidate experiments.
- MockResearchStrategist and OpenAIResearchStrategist: propose research directions from previous evidence and diagnostics.
- ResearchStrategyRunner: execute strategy rounds, evaluate experiments, write briefs, and produce summary artifacts.

This layer proposes broader research programs, while the lower-level EvolutionRunner handles tree-style mutation and posterior selection."""

from __future__ import annotations

import json
import os
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from .data_agent import FeatureStore
from .evaluator import evaluate_node
from .llm_data_planner import ALIASES, REGISTERED_FEATURE_CATALOG, REGISTERED_FEATURES
from .schemas import DataRequest, EvaluationResult, ModelFamily, ModelNode, ValidationReport, to_dict
from .utils import unique_keep_order, write_json


StrategyMode = Literal["explore", "exploit", "repair", "simplify"]
ALLOWED_MODEL_FAMILIES = {
    "linear_gaussian",
}


@dataclass
class ResearchPlan:
    round_id: int
    mode: StrategyMode
    hypothesis: str
    model_family: ModelFamily
    feature_set: list[str]
    data_requests: list[DataRequest] = field(default_factory=list)
    rationale: str = ""
    expected_effect: str = "unknown"
    difference_from_previous: str = ""
    fallback_if_data_fails: str = ""
    model_variable_integration: str = ""


@dataclass
class ResearchExperiment:
    round_id: int
    plan: ResearchPlan
    node: ModelNode
    validation_reports: list[ValidationReport]
    evaluation: EvaluationResult | None
    status: str
    notes: list[str] = field(default_factory=list)


class MockResearchStrategist:
    """Deterministic strategist for smoke tests."""

    def propose(self, round_id: int, context: dict[str, Any]) -> ResearchPlan:
        if round_id == 1:
            req = DataRequest(
                variable_name="us_jp_rate_spread",
                economic_meaning="US-Japan rate spread as a carry and monetary-policy divergence channel.",
                preferred_frequency="daily",
                source_candidates=["U.S. Treasury daily yield curve", "BOJ FM02 short-term rate"],
                transformation="us_rate - japan_rate, aligned by available_date <= prediction date",
                release_lag_assumption="market same-day or official series aligned conservatively",
                expected_direction="positive",
                leakage_risk="low if timestamps are aligned to prediction date",
            )
            return ResearchPlan(
                round_id=round_id,
                mode="explore",
                hypothesis="A wider US-Japan rate spread predicts yen depreciation.",
                model_family="linear_gaussian",
                feature_set=["usd_jpy_momentum", "us_jp_rate_spread"],
                data_requests=[req],
                rationale="First test the canonical carry channel against the momentum baseline.",
                expected_effect="positive for USD/JPY horizon return",
                difference_from_previous="Adds a macro-financial carry channel to the baseline.",
                fallback_if_data_fails="Use only usd_jpy_momentum.",
                model_variable_integration=(
                    "linear_gaussian estimates additive marginal effects of momentum and the US-Japan rate spread."
                ),
            )
        return ResearchPlan(
            round_id=round_id,
            mode="exploit",
            hypothesis="Lagged momentum may generalize better than contemporaneous momentum.",
            model_family="linear_gaussian",
            feature_set=["usd_jpy_momentum_lag_5", "usd_jpy_momentum_lag_10"],
            data_requests=[],
            rationale="If direct macro variables do not improve walk-forward likelihood, test robust lag dynamics.",
            expected_effect="ambiguous autoregressive effect",
            difference_from_previous="Switches to a parsimonious lag-only model.",
            fallback_if_data_fails="Use usd_jpy_momentum_lag_5 only.",
            model_variable_integration=(
                "linear_gaussian tests whether multiple lagged momentum terms add stable autoregressive information."
            ),
        )


class OpenAIResearchStrategist:
    """LLM strategy layer: chooses the next whole experiment from evidence feedback.

    It does not fit models, compute posterior weights, or edit data. It only
    proposes the next plan. All execution remains deterministic.
    """

    def __init__(self, model: str = "gpt-4o-mini", base_url: str | None = None):
        try:
            from openai import OpenAI
        except Exception as e:
            raise RuntimeError("openai package is not installed or unavailable on PYTHONPATH") from e
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set in the environment")
        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=base_url or os.environ.get("OPENAI_BASE_URL") or None)

    def propose(self, round_id: int, context: dict[str, Any]) -> ResearchPlan:
        prompt = self._build_prompt(round_id, context)
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a cautious quantitative research strategist for USD/JPY forecasting. "
                        "You propose the next experiment from prior evidence. You do not fit models, "
                        "compute p-values, or change evaluation results. Output JSON only."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.35,
            response_format={"type": "json_object"},
        )
        payload = json.loads(resp.choices[0].message.content or "{}")
        return self._parse_plan(round_id, payload)

    def _parse_plan(self, round_id: int, payload: dict[str, Any]) -> ResearchPlan:
        mode = str(payload.get("mode", "explore"))
        if mode not in {"explore", "exploit", "repair", "simplify"}:
            mode = "explore"
        model_family = str(payload.get("model_family", "linear_gaussian"))
        if model_family not in ALLOWED_MODEL_FAMILIES:
            model_family = "linear_gaussian"
        reqs = []
        for raw in payload.get("data_requests", []) or []:
            try:
                reqs.append(DataRequest(**raw))
            except TypeError:
                continue
        feature_set = unique_keep_order([str(x) for x in payload.get("feature_set", []) if str(x).strip()])
        if not feature_set:
            feature_set = ["usd_jpy_momentum"]
        return ResearchPlan(
            round_id=round_id,
            mode=mode,  # type: ignore[arg-type]
            hypothesis=str(payload.get("hypothesis", "")),
            model_family=model_family,  # type: ignore[arg-type]
            feature_set=feature_set,
            data_requests=reqs,
            rationale=str(payload.get("rationale", "")),
            expected_effect=str(payload.get("expected_effect", "unknown")),
            difference_from_previous=str(payload.get("difference_from_previous", "")),
            fallback_if_data_fails=str(payload.get("fallback_if_data_fails", "")),
            model_variable_integration=str(payload.get("model_variable_integration", "")),
        )

    def _build_prompt(self, round_id: int, context: dict[str, Any]) -> str:
        return f"""
We are running a research strategy loop for USD/JPY depreciation prediction.
Target is fixed: Y[t] = log USDJPY[t+h] - log USDJPY[t].
You must propose ONE next experiment for round {round_id}.

Important distinction:
- If previous experiments improved walk-forward log predictive likelihood, use mode="exploit"
  and make a small, interpretable improvement around the successful idea.
- If previous experiments did not beat the baseline but were successfully evaluated, do NOT simply replace
  the old variables with a new single variable. Prefer cumulative expansion:
  keep usd_jpy_momentum and keep one previously evaluated useful/economic variable, then add 1 or 2
  available/registered variables. In this linear-only run, keep model_family="linear_gaussian".
- If previous experiments failed because of data validation, use mode="repair" and either use a validated
  proxy or a registered feature. If previous experiments clearly overfit, simplify the linear feature set.
- Only propose a genuinely different single-variable replacement when the previous feature was invalid,
  economically inappropriate, or clearly harmful.
- You must choose variables and model_family jointly. Do not propose variables first and model later.
- You must explicitly explain how the chosen model_family mathematically integrates the chosen variables.
  For this run, model_family must be linear_gaussian, an additive OLS Gaussian model in raw selected features.
- First prefer features already in available_feature_catalog.
- Second prefer features in registered_feature_catalog / registered_feature_names because they have deterministic collectors.
- Only request new data when available/registered features cannot test the hypothesis.
- When no previous candidate beats baseline, prefer adding variables to the baseline feature set instead
  of replacing variables. For example, propose [usd_jpy_momentum, vix_change, dxy_return] rather than
  [usd_jpy_momentum, dxy_return] if vix_change was already evaluated and valid.
- Do not invent window features such as *_5d or *_20d unless they already appear in available_feature_catalog.
- You may request new data only when it tests a clear economic hypothesis and includes timestamp/release-lag assumptions.
- Do not use future information, revisions, future decisions, or future returns.
- Do not output engineered interaction feature names like a:b; this run is linear-only.

Allowed model_family:
- linear_gaussian

Evaluation feedback context:
{json.dumps(context, ensure_ascii=False, indent=2)}

Return JSON only:
{{
  "mode": "explore | exploit | repair | simplify",
  "hypothesis": "falsifiable economic/quant hypothesis",
  "model_family": "linear_gaussian",
  "feature_set": ["feature_name_1", "feature_name_2"],
  "rationale": "why this next experiment is justified by previous results",
  "expected_effect": "expected sign or ambiguity",
  "difference_from_previous": "what is new compared with prior experiments",
  "fallback_if_data_fails": "safe fallback plan",
  "model_variable_integration": "how the model_family combines the proposed variables and why this matches the hypothesis",
  "data_requests": [
    {{
      "variable_name": "feature_name",
      "economic_meaning": "meaning",
      "preferred_frequency": "daily/monthly",
      "required_start_date": "2020-01-01",
      "required_end_date": "2025-12-31",
      "source_candidates": ["specific public/official source candidates"],
      "transformation": "exact transform using only information available at prediction date",
      "release_lag_assumption": "market same-day or macro conservative lag",
      "expected_direction": "sign/ambiguous",
      "leakage_risk": "low/medium/high with reason",
      "validation_requirements": ["timestamp exists", "coverage sufficient", "no look-ahead leakage"]
    }}
  ]
}}
""".strip()


class ResearchStrategyRunner:
    """Independent evidence-feedback research loop.

    This is intentionally not a tree-evolution runner. Each round asks the
    strategist for a complete next experiment after seeing prior evidence.
    """

    def __init__(
        self,
        output_dir: Path,
        horizon: int = 20,
        data_mode: str = "mock",
        start: str = "2018-01-01",
        end: str = "2025-12-31",
        strategist: Any | None = None,
        data_planner: Any | None = None,
        execute_generated_collectors: bool = False,
    ):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.horizon = horizon
        self.feature_store = FeatureStore(
            output_dir=output_dir,
            horizon=horizon,
            data_mode=data_mode,
            start=start,
            end=end,
            data_planner=data_planner,
            execute_generated_collectors=execute_generated_collectors,
        )
        self.strategist = strategist or MockResearchStrategist()
        self.experiments: list[ResearchExperiment] = []
        self.baseline: ResearchExperiment | None = None

    def run(self, rounds: int) -> list[ResearchExperiment]:
        self.baseline = self._evaluate_baseline()
        write_json(self.output_dir / "baseline_experiment.json", to_dict(self.baseline))
        self._write_strategy_visualization()
        for round_id in range(1, rounds + 1):
            experiment = self.run_round(round_id)
            self.experiments.append(experiment)
            self._write_experiment_files(experiment)
            self._write_summary()
        return self.experiments

    def _evaluate_baseline(self) -> ResearchExperiment:
        plan = ResearchPlan(
            round_id=0,
            mode="simplify",
            hypothesis="Baseline lagged USD/JPY momentum has predictive value.",
            model_family="linear_gaussian",
            feature_set=["usd_jpy_momentum"],
            rationale="Fixed baseline for comparison.",
            model_variable_integration="linear_gaussian uses one additive lagged-momentum feature as the reference model.",
        )
        node = self._plan_to_node(plan)
        df = self.feature_store.build_dataset(node.feature_set)
        ev = evaluate_node(node, df)
        return ResearchExperiment(
            round_id=0,
            plan=plan,
            node=node,
            validation_reports=[],
            evaluation=ev,
            status="evaluated",
            notes=["baseline"],
        )

    def run_round(self, round_id: int) -> ResearchExperiment:
        context = self._build_context(round_id)
        write_json(self.output_dir / f"round_{round_id}_strategy_context.json", context)
        plan = self.strategist.propose(round_id, context)
        self._add_implicit_data_requests_for_selected_features(plan)
        node = self._plan_to_node(plan)
        reports = self.feature_store.ensure_features(plan.data_requests)
        reports.extend(self.feature_store.ensure_derived_features(node.feature_set))
        notes: list[str] = []
        if any(not r.passed for r in reports):
            status = "data_validation_failed"
            notes.append("At least one requested/derived feature failed validation.")
            experiment = ResearchExperiment(round_id, plan, node, reports, None, status, notes)
            return experiment
        try:
            df = self.feature_store.build_dataset(node.feature_set)
            ev = evaluate_node(node, df)
            return ResearchExperiment(round_id, plan, node, reports, ev, "evaluated", notes)
        except Exception as e:
            notes.append(f"evaluation failed: {e!r}")
            return ResearchExperiment(round_id, plan, node, reports, None, "evaluation_failed", notes)

    def _add_implicit_data_requests_for_selected_features(self, plan: ResearchPlan) -> None:
        """Make selected registered features collectible even if the LLM omitted data_requests.

        The strategist prompt asks the LLM to prefer existing/registered data.
        In that case the model may reasonably put a registered feature directly
        into `feature_set` without also adding a data request.  The execution
        layer still needs a request to trigger FeatureStore.ensure_features().
        This bridge keeps the prompt natural while preserving deterministic
        collection and validation.
        """
        already_requested = {req.variable_name for req in plan.data_requests}
        implicit_requests: list[DataRequest] = []
        for raw_name in plan.feature_set:
            name = str(raw_name).strip()
            if not name or name in self.feature_store.available_features or name in already_requested:
                continue
            canonical = ALIASES.get(name, name)
            if canonical not in REGISTERED_FEATURES and name not in REGISTERED_FEATURES:
                continue
            catalog_item = REGISTERED_FEATURE_CATALOG.get(canonical, REGISTERED_FEATURE_CATALOG.get(name, {}))
            implicit_requests.append(
                DataRequest(
                    variable_name=name,
                    economic_meaning=str(
                        catalog_item.get(
                            "economic_meaning",
                            f"LLM-selected registered feature {name} for the current hypothesis.",
                        )
                    ),
                    preferred_frequency=str(catalog_item.get("frequency", "daily")),
                    source_candidates=[str(catalog_item.get("description", "registered deterministic collector"))],
                    transformation=str(catalog_item.get("transformation", "registered collector transformation")),
                    release_lag_assumption=(
                        "registered deterministic collector; align by available_date <= prediction date "
                        "or market same-day for traded series"
                    ),
                    expected_direction="unknown",
                    leakage_risk="low if registered collector validation passes",
                    validation_requirements=[
                        "source recorded",
                        "timestamp exists",
                        "coverage sufficient",
                        "missing rate acceptable",
                        "no look-ahead leakage",
                    ],
                )
            )
            already_requested.add(name)
        if implicit_requests:
            plan.data_requests = [*plan.data_requests, *implicit_requests]
            suffix = (
                " Auto-added implicit data requests for selected registered features: "
                + ", ".join(req.variable_name for req in implicit_requests)
                + "."
            )
            plan.rationale = (plan.rationale + suffix).strip() if plan.rationale else suffix.strip()

    def _plan_to_node(self, plan: ResearchPlan) -> ModelNode:
        return ModelNode(
            node_id=f"strategy_round_{plan.round_id}_{plan.mode}",
            parent_id=None,
            generation=plan.round_id,
            feature_set=unique_keep_order(plan.feature_set),
            model_family=plan.model_family,
            horizon=self.horizon,
            mutation_type=f"strategy_{plan.mode}",
            llm_reason=" | ".join(x for x in [plan.rationale or plan.hypothesis, plan.model_variable_integration] if x),
            data_requests=plan.data_requests,
            data_valid=True,
        )

    def _experiment_brief(self, label: str, exp: ResearchExperiment, baseline_score: float | None = None) -> dict[str, Any]:
        """Compact result summary intended for the next LLM planning call.

        The full history can be too verbose.  This brief keeps the information
        that should influence the next proposal: model class, variables, train
        error, out-of-sample error, predictive likelihood, p-value diagnostic,
        validation failures, and whether the experiment improved on baseline.
        """
        ev = exp.evaluation
        validation_failures = [
            {
                "variable_name": r.variable_name,
                "source": r.source,
                "missing_rate": r.missing_rate,
                "reason": r.rejection_reason,
                "warnings": r.warnings[:3],
            }
            for r in exp.validation_reports
            if not r.passed
        ]
        score = ev.evidence_score if ev else None
        return {
            "label": label,
            "round_id": exp.round_id,
            "status": exp.status,
            "mode": exp.plan.mode,
            "hypothesis": exp.plan.hypothesis,
            "model_family": exp.node.model_family,
            "features": exp.node.feature_set,
            "model_variable_integration": exp.plan.model_variable_integration,
            "train_error_rmse": ev.train_rmse if ev else None,
            "generalization_error_walk_forward_rmse": ev.walk_forward_rmse if ev else None,
            "train_test_gap": ev.train_test_gap if ev else None,
            "walk_forward_log_predictive_likelihood": score,
            "bic": ev.bic if ev else None,
            "p_value_diagnostic": ev.walk_forward_chi2_p_value if ev else None,
            "improved_over_baseline_logpl": (
                bool(score is not None and baseline_score is not None and score > baseline_score)
            ),
            "evaluation_warnings": ev.warnings if ev else [],
            "validation_failures": validation_failures,
            "next_round_implication": (
                "Candidate improved over baseline; consider exploit/robustness test."
                if score is not None and baseline_score is not None and score > baseline_score
                else (
                    "No baseline improvement or not evaluated. If data validation passed, prefer cumulative expansion: "
                    "keep usd_jpy_momentum and add one or two validated/registered variables rather than replacing variables; "
                    "consider ridge/lasso/elastic_net/interaction/regime model to control complexity. "
                    "If data validation failed, repair the data source or use a registered proxy."
                )
            ),
        }

    def _build_context(self, round_id: int) -> dict[str, Any]:
        baseline_eval = to_dict(self.baseline.evaluation) if self.baseline and self.baseline.evaluation else None
        baseline_score = self.baseline.evaluation.evidence_score if self.baseline and self.baseline.evaluation else None
        history = []
        for exp in self.experiments:
            history.append({
                "round_id": exp.round_id,
                "status": exp.status,
                "mode": exp.plan.mode,
                "hypothesis": exp.plan.hypothesis,
                "features": exp.node.feature_set,
                "model_family": exp.node.model_family,
                "model_variable_integration": exp.plan.model_variable_integration,
                "evaluation": to_dict(exp.evaluation) if exp.evaluation else None,
                "validation_reports": [to_dict(r) for r in exp.validation_reports],
                "notes": exp.notes,
            })
        evaluated = [e for e in self.experiments if e.evaluation is not None]
        best = max(evaluated, key=lambda e: e.evaluation.evidence_score) if evaluated else None
        baseline_brief = (
            self._experiment_brief("baseline", self.baseline, baseline_score)
            if self.baseline is not None
            else None
        )
        round_briefs = [
            self._experiment_brief(f"round {e.round_id}", e, baseline_score)
            for e in self.experiments
        ]
        return {
            "round_id": round_id,
            "baseline_evaluation": baseline_eval,
            "baseline_brief": baseline_brief,
            "round_result_briefs_for_llm": round_briefs,
            "latest_round_brief_for_llm": round_briefs[-1] if round_briefs else baseline_brief,
            "best_experiment_so_far": {
                "round_id": best.round_id,
                "hypothesis": best.plan.hypothesis,
                "features": best.node.feature_set,
                "model_family": best.node.model_family,
                "evaluation": to_dict(best.evaluation),
            } if best and best.evaluation else None,
            "history": history,
            "available_feature_catalog": self.feature_store.feature_catalog,
            "registered_feature_names": sorted(REGISTERED_FEATURES),
            "registered_feature_catalog": REGISTERED_FEATURE_CATALOG,
            "allowed_model_families": {
                "linear_gaussian": "additive OLS Gaussian model; best for small interpretable baselines",
            },
            "strategy_guidance": [
                "If no experiment beats baseline but the runs were evaluated successfully, do not just replace variables; cumulatively add 1-2 validated/registered variables to the baseline feature set.",
                "This run is intentionally linear-only: always use model_family='linear_gaussian'. Improve by choosing better cumulative variable sets, not by switching model family.",
                "If an experiment beats baseline but p-value diagnostic is poor, exploit cautiously and test robustness.",
                "If data validation fails, either repair data mapping/source or choose a validated proxy.",
                "Only simplify when train-test gap is large, validation failed repeatedly, or the expanded model clearly overfits.",
                "Prefer one clear hypothesis per round.",
                "Prefer existing or registered data over generated collectors unless a new source is essential.",
                "Record hypotheses that would require non-linear/shrinkage models for future TODO rather than using them in this run.",
            ],
        }

    def _write_experiment_files(self, experiment: ResearchExperiment) -> None:
        write_json(self.output_dir / f"round_{experiment.round_id}_experiment.json", to_dict(experiment))
        lines = [
            f"# Research Strategy Round {experiment.round_id}",
            "",
            f"- status: {experiment.status}",
            f"- mode: {experiment.plan.mode}",
            f"- hypothesis: {experiment.plan.hypothesis}",
            f"- model family: {experiment.node.model_family}",
            f"- features: {', '.join(experiment.node.feature_set)}",
            f"- rationale: {experiment.plan.rationale}",
            f"- difference from previous: {experiment.plan.difference_from_previous}",
            f"- model-variable integration: {experiment.plan.model_variable_integration}",
            "",
        ]
        if experiment.evaluation:
            ev = experiment.evaluation
            lines.extend([
                "## Evaluation",
                "",
                f"- BIC: {ev.bic:.6f}",
                f"- holdout log predictive likelihood: {ev.evidence_score:.6f}",
                f"- train RMSE: {ev.train_rmse:.6f}",
                f"- generalization RMSE: {ev.walk_forward_rmse:.6f}",
                f"- holdout chi2 p approx: {ev.walk_forward_chi2_p_value:.6g}" if ev.walk_forward_chi2_p_value is not None else "- holdout chi2 p approx:",
                "",
            ])
        if experiment.validation_reports:
            lines.extend(["## Validation", ""])
            for r in experiment.validation_reports:
                lines.append(f"- {r.variable_name}: passed={r.passed}, source={r.source}, missing={r.missing_rate:.4f}, reason={r.rejection_reason or ''}")
        if experiment.notes:
            lines.extend(["", "## Notes", ""])
            lines.extend(f"- {x}" for x in experiment.notes)
        (self.output_dir / f"round_{experiment.round_id}_experiment.md").write_text("\n".join(lines), encoding="utf-8")

    def _write_summary(self) -> None:
        rows = []
        if self.baseline and self.baseline.evaluation:
            rows.append(("baseline", self.baseline))
        rows.extend((f"round {e.round_id}", e) for e in self.experiments)
        lines = [
            "# Research Strategy Loop Summary",
            "",
            "| item | status | mode | model | features | holdout logPL | generalization RMSE | p approx | BIC | hypothesis | model-variable integration |",
            "|---|---|---|---|---|---:|---:|---:|---:|---|---|",
        ]
        for label, exp in rows:
            ev = exp.evaluation
            wf_logpl = f"{ev.evidence_score:.3f}" if ev else ""
            wf_rmse = f"{ev.walk_forward_rmse:.6f}" if ev else ""
            pval = f"{ev.walk_forward_chi2_p_value:.3g}" if ev and ev.walk_forward_chi2_p_value is not None else ""
            bic = f"{ev.bic:.3f}" if ev else ""
            integration = exp.plan.model_variable_integration.replace("|", "/")
            lines.append(
                f"| {label} | {exp.status} | {exp.plan.mode} | {exp.node.model_family} | {', '.join(exp.node.feature_set)} | "
                f"{wf_logpl} | {wf_rmse} | {pval} | {bic} | {exp.plan.hypothesis.replace('|', '/')} | {integration} |"
            )
        (self.output_dir / "research_strategy_summary.md").write_text("\n".join(lines), encoding="utf-8")
        write_json(self.output_dir / "research_strategy_experiments.json", [to_dict(e) for e in self.experiments])
        self._write_round_briefs()
        self._write_strategy_visualization()

    def _write_round_briefs(self) -> None:
        baseline_score = self.baseline.evaluation.evidence_score if self.baseline and self.baseline.evaluation else None
        briefs = []
        if self.baseline is not None:
            briefs.append(self._experiment_brief("baseline", self.baseline, baseline_score))
        briefs.extend(self._experiment_brief(f"round {e.round_id}", e, baseline_score) for e in self.experiments)
        write_json(self.output_dir / "round_briefs.json", briefs)

        lines = [
            "# Round Briefs Sent to LLM Context",
            "",
            "These compact briefs summarize what the next LLM planning call should know from previous rounds.",
            "",
            "| item | status | model | features | train RMSE | generalization RMSE | holdout logPL | p approx | vs baseline | implication |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---|",
        ]
        for b in briefs:
            train_rmse = "" if b["train_error_rmse"] is None else f"{b['train_error_rmse']:.6f}"
            wf_rmse = "" if b["generalization_error_walk_forward_rmse"] is None else f"{b['generalization_error_walk_forward_rmse']:.6f}"
            wf_logpl = "" if b["walk_forward_log_predictive_likelihood"] is None else f"{b['walk_forward_log_predictive_likelihood']:.3f}"
            p_value = "" if b["p_value_diagnostic"] is None else f"{b['p_value_diagnostic']:.3g}"
            implication = str(b["next_round_implication"]).replace("|", "/")
            lines.append(
                f"| {b['label']} | {b['status']} | {b['model_family']} | {', '.join(b['features'])} | "
                f"{train_rmse} | {wf_rmse} | {wf_logpl} | {p_value} | "
                f"{b['improved_over_baseline_logpl']} | {implication} |"
            )
        (self.output_dir / "round_briefs.md").write_text("\n".join(lines), encoding="utf-8")

    def _write_strategy_visualization(self) -> None:
        """Draw a top-to-bottom linear research-process chart.

        Each box is one completed experiment.  The elbow arrow goes right,
        down, then left into the next box to show that the compact result brief
        from one round becomes information for the next LLM planning call.
        """
        rows: list[tuple[str, ResearchExperiment]] = []
        if self.baseline is not None:
            rows.append(("baseline", self.baseline))
        rows.extend((f"round {e.round_id}", e) for e in self.experiments)
        if not rows:
            return

        table = []
        baseline_score = self.baseline.evaluation.evidence_score if self.baseline and self.baseline.evaluation else None
        best_so_far = baseline_score
        for label, exp in rows:
            ev = exp.evaluation
            score = ev.evidence_score if ev else None
            improved_vs_best = bool(score is not None and best_so_far is not None and score > best_so_far)
            if score is not None and (best_so_far is None or score > best_so_far):
                best_so_far = score
            table.append({
                "label": label,
                "round_id": exp.round_id,
                "status": exp.status,
                "mode": exp.plan.mode,
                "model_family": exp.node.model_family,
                "features": exp.node.feature_set,
                "wf_log_predictive_likelihood": score,
                "walk_forward_rmse": ev.walk_forward_rmse if ev else None,
                "train_rmse": ev.train_rmse if ev else None,
                "bic": ev.bic if ev else None,
                "p_value_approx": ev.walk_forward_chi2_p_value if ev else None,
                "hypothesis": exp.plan.hypothesis,
                "model_variable_integration": exp.plan.model_variable_integration,
                "improved_vs_previous_best": improved_vs_best,
            })
        write_json(self.output_dir / "research_strategy_timeline.json", table)

        try:
            import matplotlib.pyplot as plt
            from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
        except Exception:
            return

        def shorten(value: str, width: int) -> str:
            return textwrap.shorten(str(value).replace("\n", " "), width=width, placeholder="...")

        def wrap_limited(prefix: str, value: str, width: int, max_lines: int) -> list[str]:
            wrapped = textwrap.wrap(f"{prefix}{value}", width=width)
            if not wrapped:
                return [prefix.rstrip()]
            if len(wrapped) > max_lines:
                wrapped = wrapped[:max_lines]
                wrapped[-1] = textwrap.shorten(wrapped[-1], width=width, placeholder="...")
            return wrapped

        n = len(rows)
        row_step = 1.52
        box_h = 1.05
        box_x = 0.05
        box_w = 0.73
        arrow_x = 0.93
        total_h = max(1.0, n * row_step)
        fig_height = max(4.8, 2.0 * n)
        fig, ax = plt.subplots(figsize=(16, fig_height))
        ax.set_xlim(0, 1.02)
        ax.set_ylim(-0.15, total_h + 0.25)
        ax.axis("off")
        ax.set_title("Research Strategy Information Flow Across Rounds", fontsize=15, pad=14)

        y_mids = [total_h - idx * row_step - 0.72 for idx in range(n)]
        if n > 1:
            bus_top = y_mids[0] - box_h * 0.24
            bus_bottom = y_mids[-1] + box_h * 0.24
            ax.plot(
                [arrow_x, arrow_x],
                [bus_top, bus_bottom],
                color="#374151",
                linewidth=1.15,
                zorder=1,
            )

        baseline_score = self.baseline.evaluation.evidence_score if self.baseline and self.baseline.evaluation else None
        running_best = baseline_score
        for idx, (label, exp) in enumerate(rows):
            y_mid = y_mids[idx]
            ev = exp.evaluation
            score = ev.evidence_score if ev else None
            if exp.status != "evaluated":
                color = "#fde2e2"
                edge = "#b91c1c"
            elif label == "baseline":
                color = "#e0f2fe"
                edge = "#0369a1"
            elif score is not None and running_best is not None and score > running_best:
                color = "#dcfce7"
                edge = "#15803d"
            else:
                color = "#f3f4f6"
                edge = "#6b7280"
            if score is not None and (running_best is None or score > running_best):
                running_best = score

            box = FancyBboxPatch(
                (box_x, y_mid - box_h / 2),
                box_w,
                box_h,
                boxstyle="round,pad=0.018,rounding_size=0.025",
                linewidth=1.5,
                edgecolor=edge,
                facecolor=color,
            )
            ax.add_patch(box)

            features = shorten(", ".join(exp.node.feature_set), 92)
            metrics = "not evaluated"
            if ev:
                ptxt = f"{ev.walk_forward_chi2_p_value:.3g}" if ev.walk_forward_chi2_p_value is not None else "NA"
                metrics = (
                    f"holdout logPL={ev.evidence_score:.2f} | generalization RMSE={ev.walk_forward_rmse:.5f} | "
                    f"train RMSE={ev.train_rmse:.5f} | p~{ptxt} | BIC={ev.bic:.1f}"
                )
            hypothesis = shorten(exp.plan.hypothesis, 132)
            integration = shorten(exp.plan.model_variable_integration or "(not provided)", 138)
            text_lines = [
                f"{label} | status={exp.status} | mode={exp.plan.mode} | model={exp.node.model_family}",
            ]
            text_lines.extend(wrap_limited("features: ", features, width=112, max_lines=1))
            text_lines.append(metrics)
            text_lines.extend(wrap_limited("hypothesis: ", hypothesis, width=112, max_lines=1))
            text_lines.extend(wrap_limited("model-variable integration: ", integration, width=112, max_lines=1))
            text = "\n".join(text_lines)
            text_artist = ax.text(
                box_x + 0.02,
                y_mid + box_h / 2 - 0.13,
                text,
                va="top",
                ha="left",
                fontsize=8.5,
                family="DejaVu Sans",
                linespacing=1.12,
                clip_on=True,
            )
            text_artist.set_clip_path(box)

            if idx < n - 1:
                next_y_mid = total_h - (idx + 1) * row_step - 0.72
                gap = 0.012
                # Offset the outgoing and incoming horizontal arrows so the
                # information flow is visually legible: current result exits
                # slightly below the current box center, then enters the next
                # box slightly above its center.
                y_out = y_mid - box_h * 0.24
                y_in = next_y_mid + box_h * 0.24
                right_start = (box_x + box_w + gap, y_out)
                right_end = (arrow_x, y_out)
                left_start = (arrow_x, y_in)
                left_end = (box_x + box_w + gap, y_in)
                right_arrow = FancyArrowPatch(
                    right_start,
                    right_end,
                    arrowstyle="-|>",
                    mutation_scale=13,
                    linewidth=1.15,
                    color="#374151",
                )
                ax.add_patch(right_arrow)
                left_arrow = FancyArrowPatch(
                    left_start,
                    left_end,
                    arrowstyle="-|>",
                    mutation_scale=13,
                    linewidth=1.15,
                    color="#374151",
                )
                ax.add_patch(left_arrow)
                ax.text(
                    arrow_x + 0.012,
                    (y_out + y_in) / 2,
                    "brief -> next LLM",
                    rotation=90,
                    va="center",
                    ha="left",
                    fontsize=7.5,
                    color="#4b5563",
                )

        fig.tight_layout()
        fig.savefig(self.output_dir / "research_strategy_timeline.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

