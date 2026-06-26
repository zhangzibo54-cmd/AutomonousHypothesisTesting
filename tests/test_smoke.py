from __future__ import annotations

from pathlib import Path

from bayes_agent_single.evolution import EvolutionRunner
from bayes_agent_single.evaluator import evaluate_node
from bayes_agent_single.schemas import ModelNode


def test_mock_evolution_smoke(tmp_path: Path | None = None):
    out = tmp_path or Path("outputs/test_mock_evolution_smoke")
    runner = EvolutionRunner(output_dir=out, mutation_count=2, top_k=2, data_mode="mock")
    results = runner.run(generations=1)
    assert len(results) == 1
    assert "usd_jpy_momentum" in runner.feature_store.available_features
    assert len(runner.parent_nodes) >= 1
    assert all(n.data_valid for n in runner.parent_nodes)
    assert abs(sum((n.posterior_weight or 0.0) for n in results[-1].candidates) - 1.0) < 1e-8


def test_supported_simple_model_families(tmp_path: Path | None = None):
    out = tmp_path or Path("outputs/test_supported_simple_model_families")
    runner = EvolutionRunner(output_dir=out, mutation_count=1, top_k=1, data_mode="mock")
    runner.initialize()
    req = runner.mutator.generate_mutations(runner.parent_nodes[0], generation=1, count=1)[0].data_requests
    runner.feature_store.ensure_features(req)
    features = ["usd_jpy_momentum", "us_jp_rate_spread"]
    df = runner.feature_store.build_dataset(features)
    for family in ["linear_gaussian", "ridge_gaussian", "quadratic_gaussian", "interaction_gaussian"]:
        node = ModelNode(
            node_id=f"test_{family}",
            parent_id=None,
            generation=0,
            feature_set=features,
            model_family=family,
        )
        result = evaluate_node(node, df)
        assert result.n_obs > 200
        assert result.parameter_count >= 2
        assert result.fitted_parameters
        assert result.bic == result.bic  # not NaN


if __name__ == "__main__":
    test_mock_evolution_smoke()
    test_supported_simple_model_families()
    print("test_mock_evolution_smoke passed")
