"""Command line entry point: `llm-eval validate` and `llm-eval run`."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from .config import ConfigError, Suite, load_suite
from .providers import ProviderError, build_provider
from .report import render_html, render_markdown
from .runner import CaseResult, run_suite, summarise

EXIT_OK = 0
EXIT_BELOW_THRESHOLD = 1
EXIT_USAGE = 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-eval",
        description="Run a YAML prompt suite against LLM providers and report "
        "accuracy, cost and latency.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate", help="check a suite file without calling any model")
    validate.add_argument("suite", type=Path)

    run = commands.add_parser("run", help="run a suite and write the reports")
    run.add_argument("suite", type=Path)
    run.add_argument("--out", type=Path, default=Path("reports"), help="output directory")
    run.add_argument(
        "--models",
        help="comma-separated model names to run (default: every model in the suite)",
    )
    run.add_argument(
        "--min-accuracy",
        type=float,
        help="exit with status 1 if any model's accuracy is below this value (0 to 1)",
    )
    run.add_argument("--quiet", action="store_true", help="do not print per-case progress")
    return parser


def _select_models(suite: Suite, names: str | None) -> Suite:
    if not names:
        return suite
    wanted = [n.strip() for n in names.split(",") if n.strip()]
    known = {m.name for m in suite.models}
    unknown = [n for n in wanted if n not in known]
    if unknown:
        raise ConfigError(
            f"--models: not in the suite: {', '.join(unknown)} (have: {', '.join(sorted(known))})"
        )
    return replace(suite, models=tuple(m for m in suite.models if m.name in wanted))


def _print_progress(result: CaseResult) -> None:
    print(f"  {result.model:<24} {result.case_id:<28} {result.status}")


def _run(args: argparse.Namespace) -> int:
    if args.min_accuracy is not None and not 0 <= args.min_accuracy <= 1:
        raise ConfigError("--min-accuracy must be between 0 and 1 (0.8 means 80%)")
    suite = _select_models(load_suite(args.suite), args.models)

    # Build every adapter first so a missing key stops the run before any call.
    providers = {spec.name: build_provider(spec) for spec in suite.models}
    judge = build_provider(suite.judge) if suite.judge else None

    print(f"Running '{suite.name}': {len(suite.cases)} cases x {len(suite.models)} models")
    run = run_suite(suite, providers, judge, on_result=None if args.quiet else _print_progress)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.md").write_text(render_markdown(run, suite), encoding="utf-8")
    (args.out / "report.html").write_text(render_html(run, suite), encoding="utf-8")
    (args.out / "results.json").write_text(
        json.dumps(run.to_dict(suite), indent=2) + "\n", encoding="utf-8"
    )

    summaries = summarise(run, suite)
    print()
    for s in summaries:
        print(f"{s.model}: {s.passed}/{s.total} passed ({s.accuracy:.1%}), {s.errors} errors")
    print(f"Reports written to {args.out}/")

    if args.min_accuracy is not None and any(s.accuracy < args.min_accuracy for s in summaries):
        print(f"At least one model is below --min-accuracy {args.min_accuracy}", file=sys.stderr)
        return EXIT_BELOW_THRESHOLD
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "validate":
            suite = load_suite(args.suite)
            print(f"OK: '{suite.name}', {len(suite.models)} models, {len(suite.cases)} cases")
            return EXIT_OK
        return _run(args)
    except FileNotFoundError as exc:
        print(f"error: file not found: {exc.filename}", file=sys.stderr)
    except (ConfigError, ProviderError) as exc:
        print(f"error: {exc}", file=sys.stderr)
    return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
