import json

import pytest

from llm_eval_harness.cli import main
from llm_eval_harness.config import load_suite, parse_suite
from llm_eval_harness.providers import build_provider
from llm_eval_harness.providers.base import Completion, ProviderError
from llm_eval_harness.report import render_html, render_markdown
from llm_eval_harness.runner import call_cost, run_suite, summarise

SUITE = {
    "name": "unit",
    "system": "sys",
    "models": [
        {
            "name": "priced",
            "provider": "mock",
            "model": "m-priced",
            "pricing": {"input_per_mtok": 2.0, "output_per_mtok": 10.0},
        },
        {"name": "unpriced", "provider": "mock", "model": "m-unpriced"},
    ],
    "cases": [
        {"id": "a", "prompt": "say a", "expect": {"type": "exact", "value": "a"}},
        {"id": "b", "prompt": "say b", "expect": {"type": "exact", "value": "b"}},
        {"id": "c", "prompt": "say c", "expect": {"type": "exact", "value": "c"}},
    ],
}


class Scripted:
    """Provider stand-in: replies per prompt, raises for prompts mapped to an exception."""

    def __init__(self, replies):
        self.replies, self.calls = replies, []

    def complete(self, model, prompt, system=None):
        self.calls.append((model, prompt, system))
        reply = self.replies[prompt]
        if isinstance(reply, Exception):
            raise reply
        return Completion(reply, input_tokens=1000, output_tokens=100, stop_reason="end_turn")


class TickingClock:
    """Each read advances by a fixed step, so every call 'takes' exactly `step` seconds."""

    def __init__(self, step):
        self.now, self.step = 0.0, step

    def __call__(self):
        self.now += self.step
        return self.now


@pytest.fixture
def run_and_suite():
    suite = parse_suite(SUITE)
    providers = {
        "priced": Scripted({"say a": "a", "say b": "wrong", "say c": ProviderError("HTTP 500")}),
        "unpriced": Scripted({"say a": "a", "say b": "b", "say c": "c"}),
    }
    run = run_suite(suite, providers, clock=TickingClock(0.25))
    return run, suite, providers


def test_runner_records_one_result_per_model_and_case(run_and_suite):
    run, _, providers = run_and_suite
    statuses = {(r.model, r.case_id): r.status for r in run.results}
    assert statuses == {
        ("priced", "a"): "pass",
        ("priced", "b"): "fail",
        ("priced", "c"): "error",
        ("unpriced", "a"): "pass",
        ("unpriced", "b"): "pass",
        ("unpriced", "c"): "pass",
    }
    assert providers["priced"].calls[0] == ("m-priced", "say a", "sys")


def test_runner_latency_cost_and_error_details(run_and_suite):
    run, _, _ = run_and_suite
    ok, _, errored = (r for r in run.results if r.model == "priced")
    assert ok.latency_ms == pytest.approx(250.0)
    # 1000 input tokens at $2/M plus 100 output tokens at $10/M.
    assert ok.cost_usd == pytest.approx(0.003)
    assert errored.latency_ms is None and errored.cost_usd is None
    assert errored.detail == "HTTP 500"


def test_summary_counts_errors_against_accuracy(run_and_suite):
    run, suite, _ = run_and_suite
    priced, unpriced = summarise(run, suite)
    assert (priced.passed, priced.failed, priced.errors, priced.total) == (1, 1, 1, 3)
    assert priced.accuracy == pytest.approx(1 / 3)
    assert priced.cost_usd == pytest.approx(0.006)
    assert priced.latency_p50_ms == pytest.approx(250.0)
    assert (priced.input_tokens, priced.output_tokens) == (2000, 200)
    assert unpriced.accuracy == 1.0
    assert unpriced.cost_usd is None


def test_call_cost_needs_price_and_token_counts():
    pricing = parse_suite(SUITE).models[0].pricing
    assert call_cost(Completion("x", 1_000_000, 0), pricing) == pytest.approx(2.0)
    assert call_cost(Completion("x", None, 5), pricing) is None
    assert call_cost(Completion("x", 5, 5), None) is None


def test_judge_cost_is_tracked_separately():
    raw = dict(SUITE)
    raw["cases"] = [{"id": "j", "prompt": "say a", "expect": {"type": "judge", "rubric": "r"}}]
    raw["judge"] = {
        "provider": "mock",
        "model": "judge",
        "pricing": {"input_per_mtok": 1.0, "output_per_mtok": 1.0},
    }
    suite = parse_suite(raw)
    answers = Scripted({"say a": "a"})

    class Judge:
        def complete(self, model, prompt, system=None):
            return Completion("PASS fine", 500_000, 500_000)

    run = run_suite(suite, {"priced": answers, "unpriced": answers}, judge=Judge())
    assert [r.status for r in run.results] == ["pass", "pass"]
    assert run.judge_calls == 2
    assert run.judge_cost_usd == pytest.approx(2.0)
    assert summarise(run, suite)[0].cost_usd == pytest.approx(0.003)  # judge not included


def test_markdown_report(run_and_suite):
    run, suite, _ = run_and_suite
    md = render_markdown(run, suite)
    assert "| priced | 1/3 | 33.3% |" in md
    assert "| unpriced | 3/3 | 100.0% |" in md
    assert "| b | FAIL | pass |" in md
    assert "| c | ERROR | pass |" in md
    assert "### priced / b (FAIL)" in md and "- Got: `'wrong'`" in md
    assert "### priced / c (ERROR)" in md and "- Detail: HTTP 500" in md
    assert "n/a" in md  # the unpriced model has no cost


def test_html_report_escapes_model_output():
    suite = parse_suite(SUITE)
    hostile = Scripted({"say a": "<script>alert(1)</script>", "say b": "b", "say c": "c"})
    run = run_suite(suite, {"priced": hostile, "unpriced": hostile})
    html = render_html(run, suite)
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert html.startswith("<!DOCTYPE html>") and '<td class="fail">FAIL</td>' in html


def test_markdown_table_cells_survive_pipes_and_newlines():
    raw = dict(SUITE)
    raw["models"] = [{"name": "a|b", "provider": "mock", "model": "m"}]
    suite = parse_suite(raw)
    run = run_suite(suite, {"a|b": Scripted({"say a": "a", "say b": "b", "say c": "c"})})
    assert "| a\\|b | 3/3 |" in render_markdown(run, suite)


def test_markdown_report_quotes_backticks_in_model_output():
    suite = parse_suite({**SUITE, "models": SUITE["models"][:1], "cases": SUITE["cases"][:2]})
    replies = {"say a": "use `def`", "say b": "```json\n{}\n```"}
    md = render_markdown(run_suite(suite, {"priced": Scripted(replies)}), suite)
    assert "- Got: ``'use `def`'``" in md
    assert "- Got: ````'```json\\n{}\\n```'````" in md


def test_cli_rejects_min_accuracy_outside_0_to_1(examples_dir, tmp_path, capsys):
    suite = str(examples_dir / "mock_suite.yaml")
    assert main(["run", suite, "--out", str(tmp_path), "--min-accuracy", "80"]) == 2
    assert "--min-accuracy" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_mock_suite_end_to_end_is_deterministic(examples_dir):
    suite = load_suite(examples_dir / "mock_suite.yaml")

    def outcome():
        providers = {m.name: build_provider(m) for m in suite.models}
        run = run_suite(suite, providers, build_provider(suite.judge))
        return [(r.model, r.case_id, r.status, r.output, r.cost_usd) for r in run.results]

    first = outcome()
    assert first == outcome()
    passed = {
        m.name: sum(1 for r in first if r[0] == m.name and r[2] == "pass") for m in suite.models
    }
    assert passed == {"mock-strong": 10, "mock-weak": 6}
    assert not [r for r in first if r[2] == "error"]


def test_cli_run_writes_reports(examples_dir, tmp_path, capsys):
    out = tmp_path / "out"
    code = main(["run", str(examples_dir / "mock_suite.yaml"), "--out", str(out), "--quiet"])
    assert code == 0
    assert "mock-strong: 10/12 passed" in capsys.readouterr().out
    assert (out / "report.md").read_text().startswith("# Eval report: mock-demo")
    assert "<table>" in (out / "report.html").read_text()
    data = json.loads((out / "results.json").read_text())
    assert len(data["results"]) == 24
    assert data["summaries"][0]["passed"] == 10
    assert data["judge"]["calls"] == 4


def test_cli_min_accuracy_and_model_filter(examples_dir, tmp_path):
    suite = str(examples_dir / "mock_suite.yaml")
    out = str(tmp_path / "out")
    assert main(["run", suite, "--out", out, "--quiet", "--min-accuracy", "0.8"]) == 1
    only_strong = ["run", suite, "--out", out, "--quiet", "--models", "mock-strong"]
    assert main([*only_strong, "--min-accuracy", "0.8"]) == 0
    assert len(json.loads((tmp_path / "out" / "results.json").read_text())["results"]) == 12


def test_cli_reports_usage_errors(examples_dir, tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    out = str(tmp_path / "out")
    assert main(["validate", str(tmp_path / "missing.yaml")]) == 2
    assert main(["run", str(examples_dir / "mock_suite.yaml"), "--out", out, "--models", "x"]) == 2
    assert main(["run", str(examples_dir / "claude_suite.yaml"), "--out", out]) == 2
    err = capsys.readouterr().err
    assert "file not found" in err and "not in the suite: x" in err
    assert "ANTHROPIC_API_KEY is not set" in err
    assert not (tmp_path / "out").exists()


def test_cli_validate(examples_dir, capsys):
    assert main(["validate", str(examples_dir / "mock_suite.yaml")]) == 0
    assert "2 models, 12 cases" in capsys.readouterr().out
