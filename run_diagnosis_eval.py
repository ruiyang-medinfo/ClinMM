"""Run diagnostic accuracy evaluation.

Examples:
    python run_diagnosis_eval.py --specialty internalmed --model-name gpt-5-medium
    python run_diagnosis_eval.py --specialty internalmed --eval-results res/internalmed/eval/gpt-5-medium.json
"""

from __future__ import annotations

import sys
import json
import asyncio
import argparse
from pathlib import Path

from dotenv import load_dotenv


REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source.eval.diagnosis_judge import DiagnosisJudge


def repo_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def resolve_eval_results_path(args, res_dir: Path) -> Path:
    if args.eval_results:
        return repo_path(args.eval_results)
    if not args.model_name:
        raise SystemExit("Please provide --eval-results or --model-name.")
    return res_dir / args.specialty / "eval" / f"{args.model_name}.json"


def resolve_conversion_dir(args, data_dir: Path) -> Path:
    return data_dir / "pmc_conversion" / args.specialty / args.resolution


def resolve_output_dir(args, res_dir: Path, eval_results_path: Path) -> Path:
    if args.output_dir:
        return repo_path(args.output_dir)
    return res_dir / args.specialty / "diagnosis" / eval_results_path.stem


def require_path(path: Path, hint: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. {hint}")


async def run_diagnosis_eval(args, eval_results_path: Path, conversion_dir: Path, output_dir: Path):
    require_path(eval_results_path, "Pass --eval-results or check --specialty/--model-name.")
    require_path(conversion_dir, "Run data conversion first.")

    judge = DiagnosisJudge(
        openai_model=args.openai_model,
        claude_model=args.claude_model,
        max_concurrent=args.max_concurrent,
        max_retries=args.max_retries,
        max_output_tokens=args.max_output_tokens,
    )

    results = await judge.evaluate_diagnostic_accuracy(eval_results_path, conversion_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "diagnosis_results.json"
    output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nDiagnostic accuracy results saved to {output_path}")
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run ClinMM diagnostic accuracy evaluation from saved res/*/eval outputs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--specialty", default="internalmed")
    parser.add_argument("--resolution", default="high_resolution")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--res-dir", default="res")
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--eval-results", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--openai-model", default="gpt-5")
    parser.add_argument("--claude-model", default="claude-sonnet-4-5-20250929")
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--max-concurrent", type=int, default=8)
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    return parser


async def main() -> None:
    load_dotenv()
    args = build_parser().parse_args()

    data_dir = repo_path(args.data_dir)
    res_dir = repo_path(args.res_dir)
    eval_results_path = resolve_eval_results_path(args, res_dir)
    conversion_dir = resolve_conversion_dir(args, data_dir)
    output_dir = resolve_output_dir(args, res_dir, eval_results_path)

    await run_diagnosis_eval(args, eval_results_path, conversion_dir, output_dir)


if __name__ == "__main__":
    asyncio.run(main())
