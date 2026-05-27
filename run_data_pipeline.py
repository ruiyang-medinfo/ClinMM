"""Run the PMC data matching and curation pipeline.

Examples:
    python run_data_pipeline.py --steps match
    python run_data_pipeline.py --specialties internalmed --steps match download extract check
    python run_data_pipeline.py --steps all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable
import pandas as pd
from dotenv import load_dotenv


REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source.pmc.matcher import save_data
from source.pmc.downloader import PMCDownloader
from source.pmc.extractor import PMCExtractor
from source.pmc.checker import PMCChecker
from source.pmc.validator import PMCValidator
from source.pmc.converter import PMCConverter
from source.pmc.controller import PMCController


DEFAULT_SPECIALTIES = (
    "dermatology",
    "emergencymed",
    "internalmed",
    "nephrology",
    "neurology",
    "oncology",
    "ophthalmology",
    "radiology",
)

PIPELINE_STEPS = (
    "match",
    "download",
    "extract",
    "check",
    "validate",
    "convert",
    "control",
)


def repo_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def parse_list(values: list[str], valid_values: tuple[str, ...], label: str) -> list[str]:
    parsed: list[str] = []
    for value in values:
        parsed.extend(item.strip() for item in value.split(",") if item.strip())

    if not parsed or parsed == ["all"]:
        return list(valid_values)

    invalid = sorted(set(parsed) - set(valid_values))
    if invalid:
        raise SystemExit(f"Unknown {label}: {', '.join(invalid)}")

    return parsed


def print_header(title: str) -> None:
    print(f"\n{'=' * 72}")
    print(title)
    print(f"{'=' * 72}")


def require_file(path: Path, hint: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. {hint}")


def run_match(specialty: str, args: argparse.Namespace) -> dict:
    pmid_file = args.pmid_dir / f"pmid_{specialty}.txt"
    out_csv = args.match_dir / f"{specialty}.csv"

    require_file(pmid_file, "Create PMID files under data/pmid first.")
    require_file(args.oa_csv, "Download or place the PMC OA list at data/oa_list/oa_list.csv.")

    args.match_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        print(f"[dry-run] Match {pmid_file} with {args.oa_csv} -> {out_csv}")
        return {"output": str(out_csv)}

    matched = save_data(str(pmid_file), str(args.oa_csv), str(out_csv))
    return {"matched_rows": len(matched), "output": str(out_csv)}


def run_download(specialty: str, args: argparse.Namespace) -> dict:
    match_csv = args.match_dir / f"{specialty}.csv"

    if args.dry_run:
        print(f"[dry-run] Download PMC packages listed in {match_csv} -> {args.download_dir / specialty}")
        return {"input": str(match_csv)}

    require_file(match_csv, "Run the match step first.")
    matched_data = pd.read_csv(match_csv)
    downloader = PMCDownloader(base_dir=args.download_dir, retries=args.download_retries)
    failed = downloader.download_by_specialty(matched_data, specialty)
    return {"total": len(matched_data), "failed": len(failed)}


def run_extract(specialty: str, args: argparse.Namespace) -> dict:
    input_dir = args.download_dir / specialty

    if args.dry_run:
        print(f"[dry-run] Extract {input_dir}/*.tar.gz -> {args.extraction_dir / specialty}")
        return {"input": str(input_dir)}

    if not input_dir.exists():
        raise FileNotFoundError(f"Missing {input_dir}. Run the download step first.")

    extractor = PMCExtractor(extract_base_dir=args.extraction_dir)
    extracted = extractor.extract_by_specialty(args.download_dir, specialty)
    return {"extracted": len(extracted)}


def run_check(specialty: str, args: argparse.Namespace) -> dict:
    input_dir = args.extraction_dir / specialty

    if args.dry_run:
        print(f"[dry-run] Check images in {input_dir} -> {args.check_dir / specialty}")
        return {"input": str(input_dir)}

    if not input_dir.exists():
        raise FileNotFoundError(f"Missing {input_dir}. Run the extract step first.")

    checker = PMCChecker(
        output_base_dir=args.check_dir,
        min_width=args.min_width,
        min_height=args.min_height,
    )
    return checker.check_by_specialty(args.extraction_dir, specialty)


def run_validate(specialty: str, args: argparse.Namespace) -> dict:
    specialty_path = f"{specialty}/{args.resolution}"
    input_dir = args.check_dir / specialty_path

    if args.dry_run:
        print(f"[dry-run] LLM-validate {input_dir} -> {args.validation_dir / specialty_path}")
        return {"input": str(input_dir)}

    if not input_dir.exists():
        raise FileNotFoundError(f"Missing {input_dir}. Run the check step first.")

    validator = PMCValidator()
    return validator.validate_by_specialty(
        checked_dir=args.check_dir,
        specialty_name=specialty_path,
        output_dir=args.validation_dir,
    )


def run_convert(specialty: str, args: argparse.Namespace) -> dict:
    specialty_path = f"{specialty}/{args.resolution}"
    input_dir = args.validation_dir / specialty_path

    if args.dry_run:
        print(f"[dry-run] Convert {input_dir} -> {args.conversion_dir / specialty_path}")
        return {"input": str(input_dir)}

    if not input_dir.exists():
        raise FileNotFoundError(f"Missing {input_dir}. Run the validate step first.")

    converter = PMCConverter()
    result = converter.convert_by_specialty(
        validated_dir=args.validation_dir,
        specialty_name=specialty_path,
        output_dir=args.conversion_dir,
    )
    return result or {}


def run_control(specialty: str, args: argparse.Namespace) -> dict:
    specialty_path = f"{specialty}/{args.resolution}"
    validated_dir = args.validation_dir / specialty_path
    converted_dir = args.conversion_dir / specialty_path

    if args.dry_run:
        print(f"[dry-run] Quality-control {validated_dir} + {converted_dir} -> {args.control_dir / specialty_path}")
        return {"validated": str(validated_dir), "converted": str(converted_dir)}

    if not validated_dir.exists():
        raise FileNotFoundError(f"Missing {validated_dir}. Run the validate step first.")
    if not converted_dir.exists():
        raise FileNotFoundError(f"Missing {converted_dir}. Run the convert step first.")

    controller = PMCController()
    return controller.evaluate_by_specialty(
        validated_dir=args.validation_dir,
        converted_dir=args.conversion_dir,
        specialty_name=specialty_path,
        output_dir=args.control_dir,
    )


STEP_RUNNERS: dict[str, Callable[[str, argparse.Namespace], dict]] = {
    "match": run_match,
    "download": run_download,
    "extract": run_extract,
    "check": run_check,
    "validate": run_validate,
    "convert": run_convert,
    "control": run_control,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the ClinMM/PMC data pipeline from PMID matching to final quality control.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--specialties",
        nargs="+",
        default=["all"],
        help="Specialties to process. Use space-separated or comma-separated values.",
    )
    parser.add_argument(
        "--steps",
        nargs="+",
        default=["all"],
        help="Pipeline steps to run. Use all, or any of: match download extract check validate convert control.",
    )
    parser.add_argument("--data-dir", default="data", help="Base data directory.")
    parser.add_argument("--resolution", default="high_resolution", help="Resolution bucket used for LLM steps.")
    parser.add_argument("--min-width", type=int, default=336, help="Minimum image width for high-resolution cases.")
    parser.add_argument("--min-height", type=int, default=336, help="Minimum image height for high-resolution cases.")
    parser.add_argument("--download-retries", type=int, default=5, help="Number of wget retries per PMC package.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned work without writing outputs or calling APIs.")
    parser.add_argument("--fail-fast", action="store_true", help="Stop after the first specialty/step error.")
    return parser


def hydrate_paths(args: argparse.Namespace) -> argparse.Namespace:
    args.data_dir = repo_path(args.data_dir)
    args.pmid_dir = args.data_dir / "pmid"
    args.oa_csv = args.data_dir / "oa_list" / "oa_list.csv"
    args.match_dir = args.data_dir / "pmc_match"
    args.download_dir = args.data_dir / "pmc_download"
    args.extraction_dir = args.data_dir / "pmc_extraction"
    args.check_dir = args.data_dir / "pmc_check"
    args.validation_dir = args.data_dir / "pmc_validation"
    args.conversion_dir = args.data_dir / "pmc_conversion"
    args.control_dir = args.data_dir / "pmc_control"
    return args


def main() -> int:
    load_dotenv()
    parser = build_parser()
    args = hydrate_paths(parser.parse_args())

    specialties = parse_list(args.specialties, DEFAULT_SPECIALTIES, "specialties")
    steps = parse_list(args.steps, PIPELINE_STEPS, "steps")

    print(f"Repository: {REPO_ROOT}")
    print(f"Data dir:   {args.data_dir}")
    print(f"Specialties: {', '.join(specialties)}")
    print(f"Steps:       {', '.join(steps)}")

    failures: list[tuple[str, str, str]] = []

    for step in steps:
        print_header(f"Step: {step}")
        runner = STEP_RUNNERS[step]

        for specialty in specialties:
            print(f"\n[{step}] {specialty}")
            try:
                result = runner(specialty, args)
                if result is not None:
                    print(f"Result: {result}")
            except Exception as exc:
                message = str(exc)
                failures.append((step, specialty, message))
                print(f"ERROR: {message}")
                if args.fail_fast:
                    raise

    if failures:
        print_header("Completed with errors")
        for step, specialty, message in failures:
            print(f"- {step}/{specialty}: {message}")
        return 1

    print_header("Completed successfully")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
