from token_cost_calculator import calculate_token_cost


def get_workflow_usage(state):

    usage = {
        "model": None,
        "input_tokens": None,
        "output_tokens": None,
        "cached_input_tokens": None,
        "estimated_cost_usd": None,
        "pricing_version": None,
        "cost_tracking_status": (
            "DETAILED_TOKEN_USAGE_REQUIRED"
        )
    }

    if state.get("selected_agent") != "mcp_agent":

        return usage

    agent_result = state.get("agent_result")

    if not isinstance(agent_result, dict):

        return usage

    model = agent_result.get("model")

    input_tokens = agent_result.get(
        "input_tokens"
    )

    output_tokens = agent_result.get(
        "output_tokens"
    )

    cached_tokens = agent_result.get(
        "cached_input_tokens"
    )

    usage["model"] = model

    usage["input_tokens"] = input_tokens

    usage["output_tokens"] = output_tokens

    usage["cached_input_tokens"] = cached_tokens

    if (
        input_tokens is None
        or output_tokens is None
    ):

        return usage

    if (
        type(input_tokens) is not int
        or type(output_tokens) is not int
        or input_tokens < 0
        or output_tokens < 0
    ):

        usage["cost_tracking_status"] = (
            "INVALID_TOKEN_USAGE"
        )

        return usage

    reported_total = agent_result.get(
        "total_tokens"
    )

    if reported_total != (
        input_tokens + output_tokens
    ):

        usage["cost_tracking_status"] = (
            "TOKEN_COUNTS_MISMATCH"
        )

        return usage

    if agent_result.get("status") != "COMPLETED":

        usage["cost_tracking_status"] = (
            "INCOMPLETE_WORKFLOW_USAGE"
        )

        return usage

    try:

        calculated = calculate_token_cost(
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached_tokens
        )

    except (ValueError, TypeError):

        usage["cost_tracking_status"] = (
            "INVALID_TOKEN_USAGE"
        )

        return usage

    usage["estimated_cost_usd"] = (
        calculated.get("estimated_cost_usd")
    )

    usage["pricing_version"] = (
        calculated.get("pricing_version")
    )

    usage["cost_tracking_status"] = (
        calculated["status"]
    )

    return usage