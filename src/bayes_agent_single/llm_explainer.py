"""Generation-level explanation helpers for Bayesian evolution runs.

This module implements:
- MockLLMExplainer: deterministic explanation for smoke tests.
- OpenAILLMExplainer: summarizes evaluated candidates, posterior changes, and validation reports with an LLM.
- save_generation_analysis: persist the analysis JSON artifact.

Explanations are diagnostic only; they do not overwrite likelihoods, priors, or posterior weights."""

from __future__ import annotations

import json
import os
from pathlib import Path

from .schemas import EvaluationResult, GenerationResult, LLMGenerationAnalysis, ModelNode, to_dict
from .utils import write_json


class MockLLMExplainer:
    """Deterministic explainer used when we do not want to spend API quota."""

    def analyze_generation(self, result: GenerationResult) -> LLMGenerationAnalysis:
        eval_by_id = {e.node_id: e for e in result.evaluations}
        candidates = sorted(result.candidates, key=lambda n: n.posterior_weight or 0.0, reverse=True)
        top = candidates[0] if candidates else None
        posterior_lines: list[str] = []
        diagnostic_lines: list[str] = []
        data_lines: list[str] = []

        for node in candidates:
            e = eval_by_id.get(node.node_id)
            if e is None:
                posterior_lines.append(
                    f"{node.node_id}: posterior={node.posterior_weight or 0.0:.4f}; not evaluated because data/model gate failed."
                )
                continue
            posterior_lines.append(
                f"{node.node_id}: posterior={node.posterior_weight or 0.0:.4f}, "
                f"holdout log predictive likelihood={e.evidence_score:.3f}, BIC={e.bic:.3f}, "
                f"features={node.feature_set}."
            )
            if e.warnings:
                diagnostic_lines.extend(f"{node.node_id}: {w}" for w in e.warnings)
            else:
                diagnostic_lines.append(
                    f"{node.node_id}: train RMSE={e.train_rmse:.6f}, generalization RMSE={e.walk_forward_rmse:.6f}."
                )

        for r in result.validation_reports:
            if r.passed:
                data_lines.append(f"{r.variable_name}: passed validation from {r.source}, missing_rate={r.missing_rate:.4f}.")
            else:
                data_lines.append(f"{r.variable_name}: rejected: {r.rejection_reason}; warnings={r.warnings[:2]}.")

        priorities = []
        if top:
            priorities.append(f"Exploit current best node {top.node_id} by testing one additional economically motivated feature.")
            priorities.append("Repair pending nodes by mapping requested variables to registered collectors or proposing a safe collector spec.")
        priorities.append("Keep horizon and target fixed; do not let LLM change the prediction task inside this run.")

        return LLMGenerationAnalysis(
            generation=result.generation,
            summary=(
                f"Generation {result.generation} selected {result.selected_parent_ids}. "
                "This is a deterministic mock analysis; replace with OpenAILLMExplainer for real LLM interpretation."
            ),
            posterior_interpretation=posterior_lines,
            data_quality_interpretation=data_lines or ["No new data was requested in this generation."],
            model_diagnostics_interpretation=diagnostic_lines or ["No evaluated model diagnostics available."],
            next_mutation_priorities=priorities,
            cautions=[
                "Posterior weights are computed from evidence scores, not from LLM judgment.",
                "Predictive association should not be interpreted as causal evidence without an identification strategy.",
            ],
        )


class OpenAILLMExplainer:
    """Real LLM explanation after model evaluation and posterior update.

    The LLM only explains results and proposes next priorities. It must not modify
    posterior weights or evidence scores.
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

    def analyze_generation(self, result: GenerationResult) -> LLMGenerationAnalysis:
        prompt = self._build_prompt(result)
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a cautious statistical research assistant. Explain model-evolution results. "
                        "Do not alter posterior weights. Do not make causal claims. Output JSON only."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            response_format={"type": "json_object"},
        )
        payload = json.loads(resp.choices[0].message.content or "{}")
        return LLMGenerationAnalysis(
            generation=result.generation,
            summary=str(payload.get("summary", "")),
            posterior_interpretation=list(payload.get("posterior_interpretation", [])),
            data_quality_interpretation=list(payload.get("data_quality_interpretation", [])),
            model_diagnostics_interpretation=list(payload.get("model_diagnostics_interpretation", [])),
            next_mutation_priorities=list(payload.get("next_mutation_priorities", [])),
            cautions=list(payload.get("cautions", [])),
        )

    def _build_prompt(self, result: GenerationResult) -> str:
        compact = {
            "generation": result.generation,
            "selected_parent_ids": result.selected_parent_ids,
            "candidates": [
                {
                    "node_id": n.node_id,
                    "parent_id": n.parent_id,
                    "features": n.feature_set,
                    "model_family": n.model_family,
                    "mutation_type": n.mutation_type,
                    "prior_weight": n.prior_weight,
                    "posterior_weight": n.posterior_weight,
                    "data_valid": n.data_valid,
                    "llm_reason": n.llm_reason,
                }
                for n in result.candidates
            ],
            "evaluations": [to_dict(e) for e in result.evaluations],
            "validation_reports": [to_dict(r) for r in result.validation_reports],
            "notes": result.notes,
        }
        return f"""
Analyze this generation of a Bayesian single-hypothesis model-evolution agent.
The posterior weights have already been computed from evidence scores; you must not change them.
Your job is to interpret model performance, data validation outcomes, pending nodes, and propose next mutation priorities.
Avoid causal claims.

Data:
{json.dumps(compact, ensure_ascii=False, indent=2)}

Return JSON with exactly these keys:
{{
  "summary": "one paragraph",
  "posterior_interpretation": ["..."],
  "data_quality_interpretation": ["..."],
  "model_diagnostics_interpretation": ["..."],
  "next_mutation_priorities": ["..."],
  "cautions": ["..."]
}}
""".strip()


def save_generation_analysis(output_dir: Path, analysis: LLMGenerationAnalysis) -> None:
    write_json(output_dir / f"generation_{analysis.generation}_llm_analysis.json", to_dict(analysis))
    md = [
        f"# LLM Analysis: Generation {analysis.generation}",
        "",
        "## Summary",
        analysis.summary,
        "",
        "## Posterior interpretation",
        *[f"- {x}" for x in analysis.posterior_interpretation],
        "",
        "## Data quality interpretation",
        *[f"- {x}" for x in analysis.data_quality_interpretation],
        "",
        "## Model diagnostics interpretation",
        *[f"- {x}" for x in analysis.model_diagnostics_interpretation],
        "",
        "## Next mutation priorities",
        *[f"- {x}" for x in analysis.next_mutation_priorities],
        "",
        "## Cautions",
        *[f"- {x}" for x in analysis.cautions],
    ]
    (output_dir / f"generation_{analysis.generation}_llm_analysis.md").write_text("\n".join(md), encoding="utf-8")

