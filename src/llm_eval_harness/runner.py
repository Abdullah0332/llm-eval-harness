"""Run every case against every model and collect one result per pair."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from .config import ModelSpec, Pricing, Suite
from .providers.base import Completion, Provider, ProviderError
from .scoring import score
from .stats import percentile, wilson_interval


@dataclass(frozen=True)
class CaseResult:
    model: str  # ModelSpec.name
    case_id: str
    status: str  # "pass", "fail" or "error"
    output: str = ""
    detail: str = ""
    latency_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    stop_reason: str | None = None


@dataclass(frozen=True)
class ModelSummary:
    model: str
    total: int
    passed: int
    failed: int
    errors: int
    accuracy: float
    accuracy_ci95: tuple[float, float] | None
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    input_tokens: int
    output_tokens: int
    cost_usd: float | None  # None when the model has no pricing in the suite


@dataclass
class RunResult:
    suite: str
    started_at: str
    results: list[CaseResult] = field(default_factory=list)
    # Judge calls are costed on their own so they do not inflate a model's bill.
    judge_model: str | None = None
    judge_calls: int = 0
    judge_cost_usd: float | None = None

    def to_dict(self, suite: Suite) -> dict:
        return {
            "suite": self.suite,
            "started_at": self.started_at,
            "summaries": [asdict(s) for s in summarise(self, suite)],
            "judge": {
                "model": self.judge_model,
                "calls": self.judge_calls,
                "cost_usd": self.judge_cost_usd,
            },
            "results": [asdict(r) for r in self.results],
        }


def call_cost(completion: Completion, pricing: Pricing | None) -> float | None:
    """Cost of one call in USD, or None if price or token counts are unknown."""
    if pricing is None or completion.input_tokens is None or completion.output_tokens is None:
        return None
    return (
        completion.input_tokens * pricing.input_per_mtok
        + completion.output_tokens * pricing.output_per_mtok
    ) / 1_000_000


def run_suite(
    suite: Suite,
    providers: Mapping[str, Provider],
    judge: Provider | None = None,
    clock: Callable[[], float] = time.perf_counter,
    on_result: Callable[[CaseResult], None] | None = None,
) -> RunResult:
    """Run the suite one call at a time, so harness concurrency does not distort latency."""
    run = RunResult(
        suite=suite.name,
        started_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        judge_model=suite.judge.name if suite.judge else None,
    )
    judge_cost = 0.0
    judge_cost_known = suite.judge is not None and suite.judge.pricing is not None

    for spec in suite.models:
        provider = providers[spec.name]
        for case in suite.cases:
            started = clock()
            try:
                completion = provider.complete(spec.model, case.prompt, suite.system)
            except ProviderError as exc:
                result = CaseResult(spec.name, case.id, "error", detail=str(exc))
            else:
                latency_ms = (clock() - started) * 1000
                verdict = score(case, completion.text, judge, suite.judge)
                if verdict.judge_completion is not None and suite.judge is not None:
                    run.judge_calls += 1
                    cost = call_cost(verdict.judge_completion, suite.judge.pricing)
                    if cost is None:
                        judge_cost_known = False
                    else:
                        judge_cost += cost
                result = CaseResult(
                    model=spec.name,
                    case_id=case.id,
                    status=verdict.status,
                    output=completion.text,
                    detail=verdict.detail,
                    latency_ms=latency_ms,
                    input_tokens=completion.input_tokens,
                    output_tokens=completion.output_tokens,
                    cost_usd=call_cost(completion, spec.pricing),
                    stop_reason=completion.stop_reason,
                )
            run.results.append(result)
            if on_result is not None:
                on_result(result)

    if judge_cost_known:
        run.judge_cost_usd = judge_cost
    return run


def summarise(run: RunResult, suite: Suite) -> list[ModelSummary]:
    return [
        _summarise_model(spec, [r for r in run.results if r.model == spec.name])
        for spec in suite.models
    ]


def _summarise_model(spec: ModelSpec, results: list[CaseResult]) -> ModelSummary:
    total = len(results)
    passed = sum(r.status == "pass" for r in results)
    errors = sum(r.status == "error" for r in results)
    latencies = [r.latency_ms for r in results if r.latency_ms is not None]
    costs = [r.cost_usd for r in results if r.cost_usd is not None]
    return ModelSummary(
        model=spec.name,
        total=total,
        passed=passed,
        failed=total - passed - errors,
        errors=errors,
        # An errored case counts against accuracy: the model did not answer it.
        accuracy=passed / total if total else 0.0,
        accuracy_ci95=wilson_interval(passed, total),
        latency_p50_ms=percentile(latencies, 50),
        latency_p95_ms=percentile(latencies, 95),
        input_tokens=sum(r.input_tokens or 0 for r in results),
        output_tokens=sum(r.output_tokens or 0 for r in results),
        cost_usd=sum(costs) if spec.pricing is not None else None,
    )
