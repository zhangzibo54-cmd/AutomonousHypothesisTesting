"""Dataclass schemas shared across the Bayesian evolution project.

This module implements:
- DataRequest: a model node's request for a new feature and its validation requirements.
- ValidationReport: the required audit record before a feature can enter evaluation.
- GeneratedCollectorSpec / DataPlanResult: structured data-planning outputs.
- ModelNode / MutationProposal: hypothesis-tree objects proposed by mutators.
- EvaluationResult / GenerationResult / LLMGenerationAnalysis: persisted experiment outputs.
- to_dict: recursive dataclass-to-dict conversion for JSON artifacts.

These schemas define the contract between LLM components, collectors, evaluators, and reporting code."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Literal

TargetType = Literal["regression", "classification"]
ModelFamily = Literal[
    "linear_gaussian",
    "ridge_gaussian",
    "quadratic_gaussian",
    "interaction_gaussian",
    "lasso_gaussian",
    "elastic_net_gaussian",
    "regime_linear_gaussian",
]


@dataclass
class DataRequest:
    variable_name: str
    economic_meaning: str
    preferred_frequency: str = "daily"
    required_start_date: str = "2015-01-01"
    required_end_date: str = "2025-12-31"
    source_candidates: list[str] = field(default_factory=list)
    transformation: str = "level_or_return"
    release_lag_assumption: str = "market variables available at t; macro variables require conservative lag"
    expected_direction: str = "unknown"
    leakage_risk: str = "unknown"
    validation_requirements: list[str] = field(default_factory=lambda: [
        "source recorded", "timestamp exists", "coverage sufficient", "missing rate acceptable", "no look-ahead leakage"
    ])


@dataclass
class ValidationReport:
    dataset_id: str
    variable_name: str
    passed: bool
    source: str
    download_time: str
    coverage_start: str
    coverage_end: str
    frequency: str
    missing_rate: float
    timestamp_check: bool
    unit_check: bool
    leakage_check: bool
    outlier_check: bool
    cleaning_steps: list[str]
    warnings: list[str] = field(default_factory=list)
    rejection_reason: str | None = None
    time_axis_check: bool = True
    availability_lag_days: int | None = None
    max_available_date: str | None = None


@dataclass
class GeneratedCollectorSpec:
    variable_name: str
    source_description: str
    allowed_domains: list[str]
    python_code: str
    expected_output_columns: list[str]
    safety_notes: list[str] = field(default_factory=list)
    execution_enabled: bool = False
    candidate_rank: int = 1
    source_probe: str = ""
    data_quality_standard: list[str] = field(default_factory=list)


@dataclass
class DataPlanResult:
    original_variable_name: str
    action: str  # use_registered_feature | generate_collector | pending
    canonical_variable_name: str | None = None
    explanation: str = ""
    generated_collector: GeneratedCollectorSpec | None = None
    generated_collectors: list[GeneratedCollectorSpec] = field(default_factory=list)
    source_discovery: list[str] = field(default_factory=list)
    data_quality_standard: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class ModelNode:
    node_id: str
    parent_id: str | None
    generation: int
    feature_set: list[str]
    model_family: ModelFamily = "linear_gaussian"
    target_type: TargetType = "regression"
    horizon: int = 20
    likelihood: str = "Gaussian"
    prior_weight: float = 1.0
    posterior_weight: float | None = None
    complexity_cost: float = 0.0
    data_cost: float = 0.0
    mutation_type: str = "root"
    llm_reason: str = "initial baseline"
    data_requests: list[DataRequest] = field(default_factory=list)
    data_valid: bool = True


@dataclass
class MutationProposal:
    parent_id: str
    mutation_type: str
    new_features: list[str]
    removed_features: list[str]
    model_family: ModelFamily
    likelihood: str
    economic_reason: str
    expected_effect: str
    complexity_delta: float
    data_cost_delta: float
    search_weight: float
    data_requests: list[DataRequest]
    fixed_horizon_check: bool = True
    probabilistic_model_check: bool = True


@dataclass
class EvaluationResult:
    node_id: str
    n_obs: int
    parameter_count: int
    log_likelihood: float
    bic: float
    evidence_score: float
    train_rmse: float
    walk_forward_rmse: float
    train_test_gap: float
    residual_summary: dict[str, float]
    walk_forward_log_predictive_likelihood: float | None = None
    walk_forward_chi2_stat: float | None = None
    walk_forward_chi2_df: int | None = None
    walk_forward_chi2_p_value: float | None = None
    fitted_parameters: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass
class GenerationResult:
    generation: int
    candidates: list[ModelNode]
    evaluations: list[EvaluationResult]
    validation_reports: list[ValidationReport]
    selected_parent_ids: list[str]
    notes: list[str] = field(default_factory=list)


@dataclass
class LLMGenerationAnalysis:
    generation: int
    summary: str
    posterior_interpretation: list[str]
    data_quality_interpretation: list[str]
    model_diagnostics_interpretation: list[str]
    next_mutation_priorities: list[str]
    cautions: list[str]


def to_dict(obj: Any) -> Any:
    if hasattr(obj, "__dataclass_fields__"):
        return asdict(obj)
    if isinstance(obj, list):
        return [to_dict(x) for x in obj]
    if isinstance(obj, dict):
        return {k: to_dict(v) for k, v in obj.items()}
    return obj
