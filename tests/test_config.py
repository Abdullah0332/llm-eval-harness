import pytest

from llm_eval_harness.config import ConfigError, load_suite, parse_suite


def minimal(**overrides):
    raw = {
        "name": "t",
        "models": [{"provider": "mock", "model": "m1"}],
        "cases": [{"id": "c1", "prompt": "hi", "expect": {"type": "exact", "value": "hello"}}],
    }
    raw.update(overrides)
    return raw


def test_parses_a_minimal_suite():
    suite = parse_suite(minimal())
    assert suite.name == "t"
    assert suite.models[0].name == "m1"
    assert suite.models[0].pricing is None
    assert suite.cases[0].expect.value == "hello"


def test_parses_pricing_and_options():
    model = {
        "name": "cheap",
        "provider": "mock",
        "model": "m1",
        "pricing": {"input_per_mtok": 1, "output_per_mtok": 2.5},
        "options": {"default_reply": "x"},
    }
    spec = parse_suite(minimal(models=[model])).models[0]
    assert (spec.pricing.input_per_mtok, spec.pricing.output_per_mtok) == (1.0, 2.5)
    assert spec.options == {"default_reply": "x"}


def test_numeric_expected_value_is_kept_as_text():
    case = {"id": "c", "prompt": "p", "expect": {"type": "exact", "value": 43}}
    assert parse_suite(minimal(cases=[case])).cases[0].expect.value == "43"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"models": []}, "'models' must be a non-empty list"),
        ({"cases": "nope"}, "'cases' must be a non-empty list"),
        ({"models": [{"provider": "mock"}]}, "'model' is required"),
        ({"models": [{"provider": "mock", "model": "a"}] * 2}, "model name 'a' is used more than"),
        ({"cases": [{"id": "c", "prompt": "p", "expect": {"type": "fuzzy"}}]}, "must be one of"),
        (
            {"cases": [{"id": "c", "prompt": "p", "expect": {"type": "contains"}}]},
            "needs a 'value'",
        ),
        (
            {"cases": [{"id": "c", "prompt": "p", "expect": {"type": "regex", "value": "("}}]},
            "invalid regex",
        ),
        (
            {"cases": [{"id": "c", "prompt": "p", "expect": {"type": "judge", "rubric": "r"}}]},
            "no 'judge' model is set",
        ),
        (
            {"models": [{"provider": "mock", "model": "a", "pricing": {"input_per_mtok": 1}}]},
            "'pricing' needs numeric",
        ),
    ],
)
def test_rejects_bad_suites(overrides, message):
    with pytest.raises(ConfigError, match=message):
        parse_suite(minimal(**overrides))


def test_duplicate_case_ids_are_rejected():
    case = {"id": "c", "prompt": "p", "expect": {"type": "exact", "value": "x"}}
    with pytest.raises(ConfigError, match="case id 'c' is used more than once"):
        parse_suite(minimal(cases=[case, case]))


def test_invalid_yaml_is_a_config_error(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("models: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_suite(path)


@pytest.mark.parametrize(
    "name", ["mock_suite.yaml", "claude_suite.yaml", "openai_compatible_suite.yaml"]
)
def test_shipped_examples_are_valid(name, examples_dir):
    suite = load_suite(examples_dir / name)
    assert suite.models and suite.cases
