import pytest

from llm_eval_harness.stats import percentile, wilson_interval


def test_wilson_small_sample_is_asymmetric():
    # Expected values are pinned from this implementation, not from a reference table.
    low, high = wilson_interval(10, 12)
    assert low == pytest.approx(0.5520, abs=5e-4)
    assert high == pytest.approx(0.9530, abs=5e-4)


def test_wilson_is_symmetric_at_one_half():
    low, high = wilson_interval(50, 100)
    assert low == pytest.approx(1 - high)
    assert low == pytest.approx(0.4038, abs=5e-4)


def test_wilson_has_width_at_the_extremes():
    low, high = wilson_interval(0, 10)
    assert low == pytest.approx(0.0) and 0.25 < high < 0.35
    low, high = wilson_interval(10, 10)
    assert high == pytest.approx(1.0) and 0.65 < low < 0.75


def test_wilson_edge_cases():
    assert wilson_interval(0, 0) is None
    with pytest.raises(ValueError):
        wilson_interval(5, 4)


def test_percentile_nearest_rank():
    values = [15.0, 20.0, 35.0, 40.0, 50.0]
    assert percentile(values, 50) == 35.0
    assert percentile(values, 95) == 50.0
    assert percentile(values, 30) == 20.0
    assert percentile(values, 100) == 50.0
    assert percentile([7.0], 50) == 7.0


def test_percentile_ignores_input_order_and_handles_empty():
    assert percentile([3.0, 1.0, 2.0], 50) == 2.0
    assert percentile([], 50) is None
    with pytest.raises(ValueError):
        percentile([1.0], 0)
