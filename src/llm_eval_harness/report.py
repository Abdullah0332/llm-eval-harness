"""Render a run as Markdown and as a self-contained HTML page."""

from __future__ import annotations

import re
from html import escape

from .config import Case, Suite
from .runner import CaseResult, ModelSummary, RunResult, summarise

MAX_OUTPUT_CHARS = 300

SUMMARY_HEADERS = [
    "Model", "Passed", "Accuracy", "95% CI", "Errors",
    "p50 latency", "p95 latency", "Input tokens", "Output tokens", "Cost (USD)",
]  # fmt: skip

STATUS_LABEL = {"pass": "pass", "fail": "FAIL", "error": "ERROR"}


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f} ms"


def _usd(value: float | None) -> str:
    return "n/a" if value is None else f"${value:.6f}"


def _summary_row(s: ModelSummary) -> list[str]:
    ci = "n/a"
    if s.accuracy_ci95 is not None:
        ci = f"{_pct(s.accuracy_ci95[0])} to {_pct(s.accuracy_ci95[1])}"
    return [
        s.model, f"{s.passed}/{s.total}", _pct(s.accuracy), ci, str(s.errors),
        _ms(s.latency_p50_ms), _ms(s.latency_p95_ms),
        str(s.input_tokens), str(s.output_tokens), _usd(s.cost_usd),
    ]  # fmt: skip


def _expected(case: Case) -> str:
    expect = case.expect
    if expect.type == "judge":
        return f"judge rubric: {expect.rubric}"
    suffix = " (ignore case)" if expect.ignore_case else ""
    return f"{expect.type}: {expect.value}{suffix}"


def _truncate(text: str) -> str:
    return text if len(text) <= MAX_OUTPUT_CHARS else text[:MAX_OUTPUT_CHARS] + " [cut]"


def _index(run: RunResult) -> dict[tuple[str, str], CaseResult]:
    return {(r.model, r.case_id): r for r in run.results}


def _judge_line(run: RunResult) -> str | None:
    if run.judge_model is None:
        return None
    return (
        f"Judge model: {run.judge_model}, {run.judge_calls} calls, "
        f"cost {_usd(run.judge_cost_usd)} (not included in the table above)."
    )


def _failures(run: RunResult) -> list[CaseResult]:
    return [r for r in run.results if r.status != "pass"]


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _md_code(text: str) -> str:
    # Markdown quotes a literal backtick with a delimiter one longer than the longest run inside.
    text = text.replace("\n", " ")
    runs = re.findall(r"`+", text)
    fence = "`" * (max(map(len, runs), default=0) + 1)
    pad = " " if text.startswith("`") or text.endswith("`") else ""
    return f"{fence}{pad}{text}{pad}{fence}"


def _md_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + " --- |" * len(headers)]
    lines += ["| " + " | ".join(_md_cell(c) for c in row) + " |" for row in rows]
    return lines


def render_markdown(run: RunResult, suite: Suite) -> str:
    by_pair = _index(run)
    cases = {c.id: c for c in suite.cases}
    models = [m.name for m in suite.models]

    lines = [f"# Eval report: {run.suite}", "", f"Run started {run.started_at} (UTC).", ""]
    lines += ["## Summary", ""]
    lines += _md_table(SUMMARY_HEADERS, [_summary_row(s) for s in summarise(run, suite)])
    lines += [
        "",
        "Accuracy is passed cases over all cases; an errored call counts as not passed. "
        "The interval is a Wilson score interval. Latency is wall-clock time per call.",
    ]
    judge_line = _judge_line(run)
    if judge_line:
        lines += ["", judge_line]

    lines += ["", "## Results by case", ""]
    lines += _md_table(
        ["Case", *models],
        [[c.id, *(STATUS_LABEL[by_pair[(m, c.id)].status] for m in models)] for c in suite.cases],
    )

    lines += ["", "## Failures and errors", ""]
    failures = _failures(run)
    if not failures:
        lines.append("None.")
    for r in failures:
        lines += [
            f"### {r.model} / {r.case_id} ({STATUS_LABEL[r.status]})",
            "",
            f"- Expected: {_md_code(_expected(cases[r.case_id]))}",
        ]
        if r.status != "error" or r.output:
            lines.append(f"- Got: {_md_code(repr(_truncate(r.output)))}")
        if r.stop_reason not in (None, "end_turn", "stop"):
            lines.append(f"- Stop reason: {r.stop_reason}")
        if r.detail:
            lines.append("- Detail: " + " ".join(r.detail.split()))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


CSS = """
body { font: 15px/1.5 system-ui, sans-serif; color: #1b1f24;
       margin: 2rem auto; max-width: 70rem; padding: 0 1rem; }
table { border-collapse: collapse; margin: 1rem 0; }
th, td { border: 1px solid #d0d7de; padding: 0.35rem 0.6rem; text-align: left; }
th { background: #f6f8fa; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
td.pass { background: #dafbe1; }
td.fail { background: #ffebe9; font-weight: 600; }
td.error { background: #fff8c5; font-weight: 600; }
code { background: #f6f8fa; padding: 0.1rem 0.3rem; border-radius: 3px; white-space: pre-wrap; }
.note { color: #57606a; }
"""


def _html_table(headers: list[str], rows: list[list[tuple[str, str]]]) -> str:
    """Each cell is (text, css_class); text is escaped here."""
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join(
        "<tr>"
        + "".join(
            f'<td class="{css}">{escape(text)}</td>' if css else f"<td>{escape(text)}</td>"
            for text, css in row
        )
        + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def render_html(run: RunResult, suite: Suite) -> str:
    by_pair = _index(run)
    cases = {c.id: c for c in suite.cases}
    models = [m.name for m in suite.models]

    summary_rows = [
        [(cell, "" if i == 0 else "num") for i, cell in enumerate(_summary_row(s))]
        for s in summarise(run, suite)
    ]
    case_rows = [
        [(c.id, "")]
        + [(STATUS_LABEL[by_pair[(m, c.id)].status], by_pair[(m, c.id)].status) for m in models]
        for c in suite.cases
    ]

    parts = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        f"<title>Eval report: {escape(run.suite)}</title>",
        f"<style>{CSS}</style></head><body>",
        f"<h1>Eval report: {escape(run.suite)}</h1>",
        f'<p class="note">Run started {escape(run.started_at)} (UTC).</p>',
        "<h2>Summary</h2>",
        _html_table(SUMMARY_HEADERS, summary_rows),
        '<p class="note">Accuracy is passed cases over all cases; an errored call counts as '
        "not passed. The interval is a Wilson score interval. Latency is wall-clock time "
        "per call.</p>",
    ]
    judge_line = _judge_line(run)
    if judge_line:
        parts.append(f'<p class="note">{escape(judge_line)}</p>')

    parts += ["<h2>Results by case</h2>", _html_table(["Case", *models], case_rows)]

    parts.append("<h2>Failures and errors</h2>")
    failures = _failures(run)
    if not failures:
        parts.append("<p>None.</p>")
    for r in failures:
        items = [f"<li>Expected: <code>{escape(_expected(cases[r.case_id]))}</code></li>"]
        if r.status != "error" or r.output:
            items.append(f"<li>Got: <code>{escape(repr(_truncate(r.output)))}</code></li>")
        if r.stop_reason not in (None, "end_turn", "stop"):
            items.append(f"<li>Stop reason: {escape(r.stop_reason)}</li>")
        if r.detail:
            items.append(f"<li>Detail: {escape(r.detail)}</li>")
        parts.append(
            f"<h3>{escape(r.model)} / {escape(r.case_id)} ({STATUS_LABEL[r.status]})</h3>"
            f"<ul>{''.join(items)}</ul>"
        )
    parts.append("</body></html>")
    return "\n".join(parts) + "\n"
