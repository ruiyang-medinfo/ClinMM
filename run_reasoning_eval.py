#!/usr/bin/env python3
"""Run diagnostic reasoning evaluation.

Examples:
    python run_reasoning_eval.py --specialty internalmed --model-name gpt-5-medium
    python run_reasoning_eval.py --eval-results res/internalmed/eval/gpt-5-medium.json
"""

from __future__ import annotations

import re
import sys
import json
import asyncio
import argparse
from pathlib import Path

from dotenv import load_dotenv


REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source.eval.reasoning_judge import ReasoningJudge


def repo_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def read_json_or_text_json(path: Path):
    content = path.read_text(encoding="utf-8")
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return content


def extract_diagnostic_reasoning_from_conversion(path: Path) -> str:
    data = read_json_or_text_json(path)

    if isinstance(data, dict):
        reasoning = data.get("diagnostic_reasoning", {})
        if isinstance(reasoning, dict):
            return reasoning.get("english", "") or ""
        if isinstance(reasoning, str):
            return reasoning

    content = str(data)
    pattern = r'"diagnostic_reasoning"\s*:\s*\{[^}]*"english"\s*:\s*"(.*?)"'
    match = re.search(pattern, content, re.DOTALL)
    return match.group(1).strip() if match else ""


def load_eval_results(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Pass --eval-results or check --specialty/--model-name.")
    return json.loads(path.read_text(encoding="utf-8"))


def extract_predicted_reasoning(eval_results):
    predicted = {}
    for case_name, result in eval_results.items():
        if "error" in result:
            continue
        final_analysis = result.get("final_analysis", {})
        if isinstance(final_analysis, dict):
            reasoning = final_analysis.get("diagnostic_reasoning", "")
            if reasoning:
                predicted[case_name] = reasoning
    return predicted


def load_ground_truth_reasoning(data_dir: Path, specialty: str, resolution: str):
    conversion_dir = data_dir / "pmc_conversion" / specialty / resolution
    if not conversion_dir.exists():
        raise FileNotFoundError(f"Missing {conversion_dir}. Run data conversion first.")

    ground_truth = {}
    for path in sorted(conversion_dir.glob("*.txt")):
        reasoning = extract_diagnostic_reasoning_from_conversion(path)
        if reasoning:
            ground_truth[path.stem] = reasoning

    print(f"Loaded {len(ground_truth)} ground-truth reasoning entries from {conversion_dir}")
    return ground_truth


def build_reasoning_cases(predicted, ground_truth, num_cases: int | None):
    case_names = sorted(set(predicted) & set(ground_truth))
    if num_cases:
        case_names = case_names[:num_cases]

    cases = [
        {
            "name": case_name,
            "predicted_reasoning": predicted[case_name],
            "ground_truth_reasoning": ground_truth[case_name],
        }
        for case_name in case_names
    ]
    print(f"Prepared {len(cases)} reasoning-evaluation cases")
    return cases


async def run_reasoning_eval(predicted, ground_truth, args, output_dir: Path):
    cases = build_reasoning_cases(predicted, ground_truth, args.cases)
    if not cases:
        print("No overlapping cases between predicted and ground truth")
        return {}

    evaluator = ReasoningJudge(
        model=args.judge_model,
        max_concurrent=args.max_concurrent,
        max_retries=args.max_retries,
        checkpoint_dir=output_dir,
    )
    results = await evaluator.evaluate_all(cases, checkpoint_every=args.checkpoint_every)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "reasoning_results.json"
    output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nReasoning evaluation results saved to {output_path}")
    return results


def resolve_eval_results_path(args, res_dir: Path) -> Path:
    if args.eval_results:
        return repo_path(args.eval_results)
    if not args.model_name:
        raise SystemExit("Please provide --eval-results or --model-name.")
    return res_dir / args.specialty / "eval" / f"{args.model_name}.json"


def resolve_output_dir(args, res_dir: Path, eval_results_path: Path) -> Path:
    if args.output_dir:
        return repo_path(args.output_dir)
    return res_dir / args.specialty / "reasoning" / eval_results_path.stem


def build_parser():
    parser = argparse.ArgumentParser(
        description="Run ClinMM ID-based diagnostic reasoning evaluation from saved res/*/eval outputs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--specialty", default="internalmed")
    parser.add_argument("--resolution", default="high_resolution")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--res-dir", default="res")
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--cases", type=int, default=None)
    parser.add_argument("--eval-results", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--judge-model", default="gpt-5.5")
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--max-concurrent", type=int, default=8)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    return parser


async def main():
    load_dotenv()
    args = build_parser().parse_args()

    data_dir = repo_path(args.data_dir)
    res_dir = repo_path(args.res_dir)
    eval_results_path = resolve_eval_results_path(args, res_dir)
    output_dir = resolve_output_dir(args, res_dir, eval_results_path)

    eval_results = load_eval_results(eval_results_path)
    predicted = extract_predicted_reasoning(eval_results)
    ground_truth = load_ground_truth_reasoning(data_dir, args.specialty, args.resolution)
    await run_reasoning_eval(predicted, ground_truth, args, output_dir)


if __name__ == "__main__":
    asyncio.run(main())
