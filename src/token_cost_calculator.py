from decimal import Decimal
from datetime import datetime, timezone


PRICING_VERSION = "2026-12-14"

MILLION = Decimal("1000000")

MODEL_PRICING = {
    "gpt-4.1-mini": {
        "input": Decimal("0.40"),
        "cached_input": Decimal("0.10"),
        "output": Decimal("1.60"),
    }
}


def resolve_model_pricing(model):

    if model in MODEL_PRICING:

        return MODEL_PRICING[model]

    if model == "gpt-4.1-mini-2025-04-14":

        return MODEL_PRICING["gpt-4.1-mini"]

    return None


def validate_token_count(value, field):

    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
    ):

        raise ValueError(
            f"{field} must be a nonnegative integer."
        )

    return value


def calculate_token_cost(
    model,
    input_tokens,
    output_tokens,
    cached_input_tokens=None
):

    pricing = resolve_model_pricing(model)

    if pricing is None:

        return {
            "model": model,
            "estimated_cost_usd": None,
            "status": "MODEL_PRICING_UNAVAILABLE"
        }

    if input_tokens is None or output_tokens is None:

        return {
            "model": model,
            "estimated_cost_usd": None,
            "status": "TOKEN_BREAKDOWN_UNAVAILABLE"
        }

    input_tokens = validate_token_count(
        input_tokens,
        "input_tokens"
    )

    output_tokens = validate_token_count(
        output_tokens,
        "output_tokens"
    )

    cache_usage_known = (
        cached_input_tokens is not None
    )

    cached_input_tokens = validate_token_count(
        cached_input_tokens
        if cache_usage_known else 0,
        "cached_input_tokens"
    )

    if cached_input_tokens > input_tokens:

        raise ValueError(
            "Cached input tokens cannot exceed "
            "total input tokens."
        )

    uncached_input_tokens = (
        input_tokens - cached_input_tokens
    )

    input_cost = (
        Decimal(uncached_input_tokens)
        * pricing["input"]
        / MILLION
    )

    cached_cost = (
        Decimal(cached_input_tokens)
        * pricing["cached_input"]
        / MILLION
    )

    output_cost = (
        Decimal(output_tokens)
        * pricing["output"]
        / MILLION
    )

    total_cost = (
        input_cost
        + cached_cost
        + output_cost
    )

    return {
        "model": model,

        "input_tokens": input_tokens,

        "output_tokens": output_tokens,

        "cached_input_tokens": (
            cached_input_tokens
            if cache_usage_known else None
        ),

        "total_tokens": (
            input_tokens + output_tokens
        ),

        "input_cost_usd": float(input_cost),

        "cached_input_cost_usd": float(cached_cost),

        "output_cost_usd": float(output_cost),

        "estimated_cost_usd": float(total_cost),

        "pricing_version": PRICING_VERSION,

        "calculated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "status": (
            "ESTIMATED"
            if cache_usage_known
            else "ESTIMATED_WITHOUT_CACHE_DISCOUNT"
        )
    }


def main():

    import json

    result = calculate_token_cost(
        model="gpt-4.1-mini",
        input_tokens=1000,
        output_tokens=200,
        cached_input_tokens=200
    )

    print("=" * 60)
    print("ENTERPRISE LLM TOKEN COST CALCULATOR")
    print("=" * 60)

    print(json.dumps(result, indent=4))

    assert abs(
        result["estimated_cost_usd"]
        - 0.00066
    ) < 0.000000001

    print("\nCost calculation: PASSED")
    print("Live API calls: 0")
    print("Payment authorized: False")


if __name__ == "__main__":

    main()