from __future__ import annotations

import argparse
import os
from pathlib import Path

from bayes_agent_single.evolution import EvolutionRunner
from bayes_agent_single.llm_data_planner import OpenAIDataPlanner, RuleBasedDataPlanner
from bayes_agent_single.llm_explainer import OpenAILLMExplainer
from bayes_agent_single.llm_mutator import OpenAILLMMutator
from bayes_agent_single.report import write_run_summary
from bayes_agent_single.visualization import write_evolution_visualizations


DEFAULT_RICE_HORIZON_MONTHS = 1
DEFAULT_USDJPY_HORIZON_BUSINESS_DAYS = 20


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line interface.

    The CLI is intentionally explicit because this project is a proof-of-concept
    research agent. Most options correspond to one conceptual part of the loop:
    LLM proposal, data planning, statistical evaluation, and output reporting.
    """
    parser = argparse.ArgumentParser(description="Bayesian Agent Evolution Single MVP")
    parser.add_argument("--mock", action="store_true", help="Use deterministic mock LLM; default and recommended for smoke test.")
    parser.add_argument("--real-llm", action="store_true", help="Reserved for future real LLM mutation.")
    parser.add_argument("--real-explainer", action="store_true", help="Use OpenAI to explain each generation after evaluation.")
    parser.add_argument("--real-data-planner", action="store_true", help="Use OpenAI to map missing data requests or propose collector specs.")
    parser.add_argument("--execute-generated-collectors", action="store_true", help="Execute LLM-generated collector code after static safety checks and no-lookahead alignment.")
    parser.add_argument("--force-generate-collectors", action="store_true", help="Ask the LLM data planner to generate collector code when no safe registered mapping exists.")
    parser.add_argument("--llm-model", default="gpt-4o-mini")
    parser.add_argument("--official-openai", action="store_true", help="Ignore OPENAI_BASE_URL and use the official OpenAI endpoint.")
    parser.add_argument("--openai-base-url", default=None, help="Optional OpenAI-compatible base URL. Leave unset for official OpenAI.")
    parser.add_argument("--data-mode", choices=["mock", "real"], default="mock", help="mock uses synthetic local data; real downloads market/FRED data on demand.")
    parser.add_argument("--task", choices=["usdjpy", "rice"], default="usdjpy", help="Forecasting task/data backend.")
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--horizon", type=int, default=None, help="Forecast horizon. Defaults: usdjpy=20 business days, rice=1 month.")
    parser.add_argument("--target-mode", choices=["forecast_return", "price_level", "raw_price_level", "next_log_price_level"], default="forecast_return", help="For rice: forecast_return uses future log return; price_level uses Y_t=log(rice_price_t); raw_price_level uses Y_t=rice_price_t; next_log_price_level uses Y_t=log(rice_price_{t+h}) for hypothesis tests.")
    parser.add_argument("--score-mode", choices=["evidence", "bic"], default="evidence", help="Posterior model-score basis: walk-forward evidence or BIC approximation.")
    parser.add_argument("--generations", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--mutation-count", type=int, default=2)
    parser.add_argument("--output-dir", type=str, default="outputs/run_mock")
    return parser


def configure_openai_endpoint(args: argparse.Namespace) -> None:
    """Configure OpenAI-compatible endpoint environment variables."""
    if args.official_openai:
        os.environ.pop("OPENAI_BASE_URL", None)
    elif args.openai_base_url:
        os.environ["OPENAI_BASE_URL"] = args.openai_base_url


def default_horizon(task_name: str) -> int:
    """Return the default forecast horizon for each task backend."""
    if task_name == "rice":
        return DEFAULT_RICE_HORIZON_MONTHS
    return DEFAULT_USDJPY_HORIZON_BUSINESS_DAYS


def build_runner(args: argparse.Namespace) -> EvolutionRunner:
    """Construct the evolution runner and all optional LLM components."""
    out_dir = Path(args.output_dir)
    horizon = args.horizon if args.horizon is not None else default_horizon(args.task)

    mutator = OpenAILLMMutator(model=args.llm_model) if args.real_llm else None
    explainer = OpenAILLMExplainer(model=args.llm_model) if args.real_explainer else None
    data_planner = (
        OpenAIDataPlanner(output_dir=out_dir, model=args.llm_model, force_generate=args.force_generate_collectors, task_name=args.task)
        if args.real_data_planner
        else RuleBasedDataPlanner(output_dir=out_dir, task_name=args.task)
    )

    return EvolutionRunner(
        output_dir=out_dir,
        horizon=horizon,
        mutation_count=args.mutation_count,
        top_k=args.top_k,
        data_mode=args.data_mode,
        start=args.start,
        end=args.end,
        mutator=mutator,
        explainer=explainer,
        data_planner=data_planner,
        execute_generated_collectors=args.execute_generated_collectors,
        task_name=args.task,
        score_mode=args.score_mode,
        target_mode=args.target_mode,
    )


def write_outputs(args: argparse.Namespace, runner: EvolutionRunner, results: list) -> tuple[Path, dict]:
    """Write text summaries and visualizations for a completed run."""
    out_dir = Path(args.output_dir)
    summary_path = write_run_summary(out_dir, results, runner.parent_nodes)
    visualization_manifest = write_evolution_visualizations(
        out_dir,
        results,
        runner.all_nodes,
        runner.root_evaluation,
        runner.feature_store,
        runner.generation_analyses,
        initial_evaluations=runner.initial_evaluations,
    )
    return summary_path, visualization_manifest


def print_run_summary(
    args: argparse.Namespace,
    runner: EvolutionRunner,
    results: list,
    summary_path: Path,
    visualization_manifest: dict,
) -> None:
    """Print a concise terminal summary after the run finishes."""
    print("Bayesian Agent Evolution Single MVP finished.")
    print(f"generations: {len(results)}")
    print(f"validated features now available: {sorted(runner.feature_store.available_features)}")
    print("data collection log:")
    for item in runner.feature_store.collection_log:
        print(" -", item)
    print("selected final parents:")
    for node in runner.parent_nodes:
        print(
            f" - {node.node_id}: posterior={node.posterior_weight:.4f}, "
            f"features={node.feature_set}, mutation={node.mutation_type}"
        )
    print(f"outputs saved to: {Path(args.output_dir).resolve()}")
    print(f"summary report: {summary_path.resolve()}")
    print("visualizations:")
    for key, value in visualization_manifest.items():
        print(f" - {key}: {value}")


def main() -> None:
    args = build_parser().parse_args()
    configure_openai_endpoint(args)
    runner = build_runner(args)
    results = runner.run(generations=args.generations)
    summary_path, visualization_manifest = write_outputs(args, runner, results)
    print_run_summary(args, runner, results, summary_path, visualization_manifest)


if __name__ == "__main__":
    main()
