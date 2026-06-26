from __future__ import annotations

import argparse
import json
from pathlib import Path

from bayes_agent_single.data_agent import FeatureStore
from bayes_agent_single.schemas import (
    DataRequest,
    EvaluationResult,
    GenerationResult,
    LLMGenerationAnalysis,
    ModelNode,
    ValidationReport,
)
from bayes_agent_single.visualization import write_evolution_visualizations


def _node(payload: dict) -> ModelNode:
    payload = dict(payload)
    payload["data_requests"] = [DataRequest(**r) for r in payload.get("data_requests", [])]
    return ModelNode(**payload)


def _evaluation(payload: dict) -> EvaluationResult:
    return EvaluationResult(**payload)


def _validation(payload: dict) -> ValidationReport:
    return ValidationReport(**payload)


def _generation(payload: dict) -> GenerationResult:
    return GenerationResult(
        generation=payload["generation"],
        candidates=[_node(x) for x in payload.get("candidates", [])],
        evaluations=[_evaluation(x) for x in payload.get("evaluations", [])],
        validation_reports=[_validation(x) for x in payload.get("validation_reports", [])],
        selected_parent_ids=list(payload.get("selected_parent_ids", [])),
        notes=list(payload.get("notes", [])),
    )


def _analysis(payload: dict) -> LLMGenerationAnalysis:
    return LLMGenerationAnalysis(**payload)


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate visualizations for an existing run directory.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data-mode", choices=["real", "mock"], default="real")
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2025-12-31")
    args = parser.parse_args()

    out = Path(args.output_dir)
    nodes_payload = json.loads((out / "all_nodes.json").read_text(encoding="utf-8"))
    nodes = {node_id: _node(payload) for node_id, payload in nodes_payload.items()}

    generations: list[GenerationResult] = []
    for path in sorted(out.glob("generation_[0-9]*.json")):
        if "llm_analysis" in path.name:
            continue
        generations.append(_generation(json.loads(path.read_text(encoding="utf-8"))))

    analyses: list[LLMGenerationAnalysis] = []
    for path in sorted(out.glob("generation_*_llm_analysis.json")):
        analyses.append(_analysis(json.loads(path.read_text(encoding="utf-8"))))

    root_eval = None
    root_path = out / "root_evaluation.json"
    if root_path.exists():
        root_eval = _evaluation(json.loads(root_path.read_text(encoding="utf-8")))

    feature_store = FeatureStore(output_dir=out, data_mode=args.data_mode, start=args.start, end=args.end)
    requested_features = sorted({f for n in nodes.values() for f in n.feature_set})
    for feature in requested_features:
        if feature in feature_store.available_features:
            continue
        cached = feature_store._try_load_cached_feature(feature)
        if cached is not None and cached.passed:
            feature_store.validated_features.add(feature)
            continue
        feature_store.ensure_derived_features([feature])

    manifest = write_evolution_visualizations(
        out,
        generations,
        nodes,
        root_eval,
        feature_store,
        analyses,
    )
    print("Regenerated visualizations:")
    for key, value in manifest.items():
        print(f" - {key}: {value}")


if __name__ == "__main__":
    main()
