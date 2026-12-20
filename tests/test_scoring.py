import pytest

from llm_eval_harness.config import Case, Expectation, ModelSpec
from llm_eval_harness.providers.base import Completion, ProviderError
from llm_eval_harness.scoring import parse_verdict, score

JUDGE_SPEC = ModelSpec(name="judge", provider="mock", model="judge-model")


def case(check, value=None, ignore_case=False, rubric=None):
    return Case("c", "the question", Expectation(check, value, rubric, ignore_case))


class FixedJudge:
    """Judge stand-in that returns one reply and records the prompts it saw."""

    def __init__(self, reply=None, error=None):
        self.reply, self.error, self.prompts = reply, error, []

    def complete(self, model, prompt, system=None):
        self.prompts.append((model, prompt, system))
        if self.error:
            raise self.error
        return Completion(self.reply, 10, 2)


@pytest.mark.parametrize(
    ("check", "value", "ignore_case", "output", "expected"),
    [
        ("exact", "Paris", False, "Paris", "pass"),
        ("exact", "Paris", False, "  Paris\n", "pass"),  # surrounding whitespace is ignored
        ("exact", "Paris", False, "paris", "fail"),
        ("exact", "Paris", True, "PARIS", "pass"),
        ("exact", "Paris", False, "Paris.", "fail"),
        ("exact", "New York", False, "New   York", "pass"),  # inner whitespace is collapsed
        ("contains", "def", False, "The keyword is def.", "pass"),
        ("contains", "jupiter", False, "Jupiter", "fail"),
        ("contains", "jupiter", True, "Jupiter", "pass"),
        ("regex", r"^\d{4}-\d{2}-\d{2}$", False, "2024-03-03", "pass"),
        ("regex", r"^\d{4}-\d{2}-\d{2}$", False, "on 2024-03-03", "fail"),
        ("regex", r"#ff0000", True, "#FF0000", "pass"),
    ],
)
def test_string_checks(check, value, ignore_case, output, expected):
    assert score(case(check, value, ignore_case), output).status == expected


def test_judge_pass_and_fail():
    judged = case("judge", rubric="must mention cats")
    passed = score(judged, "cats", FixedJudge("PASS mentions cats"), JUDGE_SPEC)
    failed = score(judged, "dogs", FixedJudge("FAIL no cats"), JUDGE_SPEC)
    assert (passed.status, failed.status) == ("pass", "fail")
    assert passed.judge_completion.input_tokens == 10


def test_judge_prompt_carries_question_rubric_and_answer():
    judge = FixedJudge("PASS")
    score(case("judge", rubric="must mention cats"), "I like cats", judge, JUDGE_SPEC)
    model, prompt, system = judge.prompts[0]
    assert model == "judge-model"
    assert "the question" in prompt and "must mention cats" in prompt
    assert "<answer>\nI like cats\n</answer>" in prompt
    assert system


def test_unreadable_judge_reply_is_an_error_not_a_fail():
    result = score(case("judge", rubric="r"), "x", FixedJudge("It depends."), JUDGE_SPEC)
    assert result.status == "error"
    assert result.judge_completion is not None  # the call still cost tokens


def test_judge_provider_failure_is_an_error():
    judge = FixedJudge(error=ProviderError("boom"))
    result = score(case("judge", rubric="r"), "x", judge, JUDGE_SPEC)
    assert result.status == "error" and "boom" in result.detail


def test_judge_check_without_judge_is_an_error():
    assert score(case("judge", rubric="r"), "x").status == "error"


@pytest.mark.parametrize(
    ("reply", "verdict"),
    [
        ("PASS", True),
        ("pass because", True),
        ("**FAIL** wrong", False),
        ("  Fail.", False),
        ("PASSABLE", None),
        ("The answer should PASS", None),
        ("", None),
    ],
)
def test_parse_verdict(reply, verdict):
    assert parse_verdict(reply) is verdict
