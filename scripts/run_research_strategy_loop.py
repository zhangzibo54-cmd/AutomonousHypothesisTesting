from __future__ import annotations

import argparse
import os
from pathlib import Path

from bayes_agent_single.llm_data_planner import OpenAIDataPlanner, RuleBasedDataPlanner
from bayes_agent_single.research_strategy import (
    MockResearchStrategist,
    OpenAIResearchStrategist,
    ResearchStrategyRunner,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evidence-feedback research strategy loop for USD/JPY forecasting")
    parser.add_argument("--real-strategist", action="store_true", help="Use OpenAI as the round-level research strategist.")
    parser.add_argument("--real-data-planner", action="store_true", help="Use OpenAI to map missing data requests or propose collectors.")
    parser.add_argument("--execute-generated-collectors", action="store_true")
    parser.add_argument("--force-generate-collectors", action="store_true")
    parser.add_argument("--official-openai", action="store_true")
    parser.add_argument("--openai-base-url", default=None)
    parser.add_argument("--llm-model", default="gpt-4o-mini")
    parser.add_argument("--data-mode", choices=["mock", "real"], default="mock")
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--output-dir", default="outputs/research_strategy_loop")
    args = parser.parse_args()

    if args.official_openai:
        os.environ.pop("OPENAI_BASE_URL", None)
    elif args.openai_base_url:
        os.environ["OPENAI_BASE_URL"] = args.openai_base_url

    out_dir = Path(args.output_dir)
    strategist = (
        OpenAIResearchStrategist(model=args.llm_model)
        if args.real_strategist
        else MockResearchStrategist()
    )
    data_planner = (
        OpenAIDataPlanner(out_dir, model=args.llm_model, force_generate=args.force_generate_collectors)
        if args.real_data_planner
        else RuleBasedDataPlanner(out_dir)
    )

    runner = ResearchStrategyRunner(
        output_dir=out_dir,
        data_mode=args.data_mode,
        start=args.start,
        end=args.end,
        strategist=strategist,
        data_planner=data_planner,
        execute_generated_collectors=args.execute_generated_collectors,
    )
    experiments = runner.run(rounds=args.rounds)

    print("Research strategy loop finished.")
    print(f"rounds: {len(experiments)}")
    print(f"validated features now available: {sorted(runner.feature_store.available_features)}")
    print("experiments:")
    for exp in experiments:
        ev = exp.evaluation
        if ev is None:
            print(f" - round {exp.round_id}: status={exp.status}, features={exp.node.feature_set}")
        else:
            print(
                f" - round {exp.round_id}: status={exp.status}, mode={exp.plan.mode}, "
                f"features={exp.node.feature_set}, model={exp.node.model_family}, "
                f"WF_logPL={ev.evidence_score:.3f}, WF_RMSE={ev.walk_forward_rmse:.6f}"
            )
    print(f"outputs saved to: {out_dir.resolve()}")
    print(f"summary: {(out_dir / 'research_strategy_summary.md').resolve()}")
    print(f"timeline plot: {(out_dir / 'research_strategy_timeline.png').resolve()}")
    print(f"timeline json: {(out_dir / 'research_strategy_timeline.json').resolve()}")


if __name__ == "__main__":
    main()
