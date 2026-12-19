import sys

from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "src"))


from token_cost_calculator import (
    calculate_token_cost,
    resolve_model_pricing,
)


# Test 1
def test_standard_token_cost():

    result = calculate_token_cost(
        "gpt-4.1-mini",
        1000000,
        1000000,
        0
    )

    assert result["estimated_cost_usd"] == (
        pytest.approx(2.00)
    )


# Test 2
def test_cached_token_discount():

    result = calculate_token_cost(
        "gpt-4.1-mini",
        1000000,
        0,
        1000000
    )

    assert result["estimated_cost_usd"] == (
        pytest.approx(0.10)
    )


# Test 3
def test_mixed_cached_and_uncached_usage():

    result = calculate_token_cost(
        "gpt-4.1-mini",
        1000,
        200,
        200
    )

    assert result["estimated_cost_usd"] == (
        pytest.approx(0.00066)
    )


# Test 4
def test_zero_token_usage():

    result = calculate_token_cost(
        "gpt-4.1-mini",
        0,
        0,
        0
    )

    assert result["estimated_cost_usd"] == 0


# Test 5
def test_unknown_model_pricing():

    result = calculate_token_cost(
        "unknown-model",
        1000,
        200
    )

    assert result["estimated_cost_usd"] is None

    assert result["status"] == (
        "MODEL_PRICING_UNAVAILABLE"
    )


# Test 6
def test_missing_token_breakdown():

    result = calculate_token_cost(
        "gpt-4.1-mini",
        None,
        None
    )

    assert result["estimated_cost_usd"] is None


# Test 7
def test_unknown_cache_usage():

    result = calculate_token_cost(
        "gpt-4.1-mini",
        1000,
        200
    )

    assert result["cached_input_tokens"] is None

    assert result["status"] == (
        "ESTIMATED_WITHOUT_CACHE_DISCOUNT"
    )

    assert result["estimated_cost_usd"] == (
        pytest.approx(0.00072)
    )


# Test 8
def test_negative_input_tokens_rejected():

    with pytest.raises(ValueError):

        calculate_token_cost(
            "gpt-4.1-mini",
            -100,
            200
        )


# Test 9
def test_negative_output_tokens_rejected():

    with pytest.raises(ValueError):

        calculate_token_cost(
            "gpt-4.1-mini",
            1000,
            -200
        )


# Test 10
def test_invalid_cached_token_count():

    with pytest.raises(ValueError):

        calculate_token_cost(
            "gpt-4.1-mini",
            1000,
            200,
            1001
        )


# Test 11
def test_versioned_model_pricing():

    assert resolve_model_pricing(
        "gpt-4.1-mini-2025-04-14"
    ) == resolve_model_pricing(
        "gpt-4.1-mini"
    )


# Test 12
def test_total_tokens_not_double_counted():

    result = calculate_token_cost(
        "gpt-4.1-mini",
        1000,
        200,
        200
    )

    assert result["total_tokens"] == 1200


# Test 13
def test_fractional_tokens_rejected():

    with pytest.raises(ValueError):

        calculate_token_cost(
            "gpt-4.1-mini",
            1000.5,
            200
        )


# Test 14
def test_boolean_tokens_rejected():

    with pytest.raises(ValueError):

        calculate_token_cost(
            "gpt-4.1-mini",
            True,
            200
        )


# Test 15
def test_cost_components_reconcile():

    result = calculate_token_cost(
        "gpt-4.1-mini",
        1500,
        350,
        500
    )

    components = (
        result["input_cost_usd"]
        + result["cached_input_cost_usd"]
        + result["output_cost_usd"]
    )

    assert result["estimated_cost_usd"] == (
        pytest.approx(components)
    )