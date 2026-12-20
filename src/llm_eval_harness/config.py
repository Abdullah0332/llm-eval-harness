"""Load and validate a suite file."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

CHECK_TYPES = ("exact", "contains", "regex", "judge")


class ConfigError(ValueError):
    """The suite file is missing something or has a value we cannot use."""


@dataclass(frozen=True)
class Pricing:
    """USD per million tokens."""

    input_per_mtok: float
    output_per_mtok: float


@dataclass(frozen=True)
class ModelSpec:
    name: str  # label used in the report, unique within a suite
    provider: str
    model: str  # model id sent to the provider
    pricing: Pricing | None = None
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Expectation:
    type: str
    value: str | None = None
    rubric: str | None = None
    ignore_case: bool = False


@dataclass(frozen=True)
class Case:
    id: str
    prompt: str
    expect: Expectation


@dataclass(frozen=True)
class Suite:
    name: str
    models: tuple[ModelSpec, ...]
    cases: tuple[Case, ...]
    system: str | None = None
    judge: ModelSpec | None = None


def load_suite(path: str | Path) -> Suite:
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: not valid YAML: {exc}") from exc
    return parse_suite(raw, source=str(path))


def parse_suite(raw: Any, source: str = "<suite>") -> Suite:
    if not isinstance(raw, dict):
        raise ConfigError(f"{source}: top level must be a mapping")

    models = tuple(
        _parse_model(m, f"{source}: models[{i}]")
        for i, m in enumerate(_require_list(raw, "models", source))
    )
    cases = tuple(
        _parse_case(c, f"{source}: cases[{i}]")
        for i, c in enumerate(_require_list(raw, "cases", source))
    )
    _reject_duplicates([m.name for m in models], f"{source}: model name")
    _reject_duplicates([c.id for c in cases], f"{source}: case id")

    judge = None
    if raw.get("judge") is not None:
        judge = _parse_model(raw["judge"], f"{source}: judge")
    if judge is None and any(c.expect.type == "judge" for c in cases):
        raise ConfigError(f"{source}: a case uses a judge check but no 'judge' model is set")

    system = raw.get("system")
    if system is not None and not isinstance(system, str):
        raise ConfigError(f"{source}: 'system' must be a string")

    return Suite(
        name=str(raw.get("name") or Path(source).stem),
        models=models,
        cases=cases,
        system=system,
        judge=judge,
    )


def _require_list(raw: dict, key: str, source: str) -> list:
    value = raw.get(key)
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{source}: '{key}' must be a non-empty list")
    return value


def _reject_duplicates(values: list[str], what: str) -> None:
    seen: set[str] = set()
    for value in values:
        if value in seen:
            raise ConfigError(f"{what} '{value}' is used more than once")
        seen.add(value)


def _parse_model(raw: Any, where: str) -> ModelSpec:
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: must be a mapping")
    for key in ("provider", "model"):
        if not isinstance(raw.get(key), str) or not raw[key]:
            raise ConfigError(f"{where}: '{key}' is required")

    pricing = None
    if raw.get("pricing") is not None:
        try:
            pricing = Pricing(
                input_per_mtok=float(raw["pricing"]["input_per_mtok"]),
                output_per_mtok=float(raw["pricing"]["output_per_mtok"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigError(
                f"{where}: 'pricing' needs numeric input_per_mtok and output_per_mtok"
            ) from exc
        if pricing.input_per_mtok < 0 or pricing.output_per_mtok < 0:
            raise ConfigError(f"{where}: prices cannot be negative")

    options = raw.get("options") or {}
    if not isinstance(options, dict):
        raise ConfigError(f"{where}: 'options' must be a mapping")

    return ModelSpec(
        name=str(raw.get("name") or raw["model"]),
        provider=raw["provider"],
        model=raw["model"],
        pricing=pricing,
        options=options,
    )


def _parse_case(raw: Any, where: str) -> Case:
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: must be a mapping")
    for key in ("id", "prompt"):
        if not isinstance(raw.get(key), str) or not raw[key]:
            raise ConfigError(f"{where}: '{key}' is required")
    return Case(
        id=raw["id"],
        prompt=raw["prompt"],
        expect=_parse_expectation(raw.get("expect"), f"{where} ({raw['id']})"),
    )


def _parse_expectation(raw: Any, where: str) -> Expectation:
    if not isinstance(raw, dict) or raw.get("type") not in CHECK_TYPES:
        raise ConfigError(f"{where}: 'expect.type' must be one of {', '.join(CHECK_TYPES)}")
    check = raw["type"]
    ignore_case = bool(raw.get("ignore_case", False))

    if check == "judge":
        if not isinstance(raw.get("rubric"), str) or not raw["rubric"].strip():
            raise ConfigError(f"{where}: a judge check needs a 'rubric'")
        return Expectation(type=check, rubric=raw["rubric"])

    if raw.get("value") is None:
        raise ConfigError(f"{where}: a {check} check needs a 'value'")
    value = str(raw["value"])
    if check == "regex":
        try:
            re.compile(value)
        except re.error as exc:
            raise ConfigError(f"{where}: invalid regex: {exc}") from exc
    return Expectation(type=check, value=value, ignore_case=ignore_case)
