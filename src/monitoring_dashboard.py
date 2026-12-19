import pandas as pd
import streamlit as st


def render_monitoring_dashboard(
    api_request,
    role
):

    st.header("Enterprise LLMOps Monitoring")

    st.caption(
        "Persistent operational telemetry | "
        "SQLite-backed monitoring"
    )

    if role not in ("MANAGER", "ADMIN"):

        st.warning(
            "Persistent monitoring is restricted "
            "to managers and administrators."
        )

        return

    st.button(
        "Refresh Monitoring Metrics",
        key="refresh_persistent_metrics"
    )

    success, summary = api_request(
        "GET",
        "/api/v1/monitoring/summary"
    )

    if not success:

        st.error(
            summary.get(
                "detail",
                "Unable to retrieve monitoring metrics."
            )
        )

        return

    st.success(
        "Persistent telemetry database connected"
    )

    # =====================================================
    # Executive operational metrics
    # =====================================================

    st.subheader("Operational Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Requests",
        summary["total_requests"]
    )

    c2.metric(
        "Completed Workflows",
        summary["completed_workflows"]
    )

    c3.metric(
        "Completion Rate",
        f'{summary["completion_rate_percent"]:.2f}%'
    )

    c4.metric(
        "Average Server Latency",
        f'{summary["average_latency_ms"] / 1000:.2f}s'
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Reported Tokens",
        f'{summary["total_tokens"]:,}'
    )

    c2.metric(
        "Model Calls",
        summary["total_model_calls"]
    )

    c3.metric(
        "MCP Tool Calls",
        summary["total_tool_calls"]
    )

    c4.metric(
        "Maximum Server Latency",
        f'{summary["maximum_latency_ms"] / 1000:.2f}s'
    )

    st.divider()

    # =====================================================
    # Reliability and security monitoring
    # =====================================================

    st.subheader("Reliability and Security")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Failed Requests",
        summary["failed_requests"]
    )

    c2.metric(
        "Denied Requests",
        summary["denied_requests"]
    )

    c3.metric(
        "Other Workflows",
        summary["other_workflows"]
    )

    distribution = pd.DataFrame({
        "Status": [
            "Completed",
            "Failed",
            "Denied",
            "Other"
        ],
        "Requests": [
            summary["completed_workflows"],
            summary["failed_requests"],
            summary["denied_requests"],
            summary["other_workflows"]
        ]
    })

    st.bar_chart(
        distribution.set_index("Status")
    )

    if summary.get("payment_authorized") is False:

        st.success("Payment execution: Disabled")

    else:

        st.error(
            "Unexpected financial safety status."
        )

    st.divider()

    # =====================================================
    # API usage monitoring
    # =====================================================

    st.subheader("LLM Usage and Cost Monitoring")

    c1, c2, c3 = st.columns(3)

    input_tokens = summary.get(
        "total_input_tokens"
    )

    output_tokens = summary.get(
        "total_output_tokens"
    )

    cached_tokens = summary.get(
        "total_cached_input_tokens"
    )

    c1.metric(
        "Tracked Input Tokens",
        f"{input_tokens:,}"
        if input_tokens is not None
        else "Unavailable"
    )

    c2.metric(
        "Tracked Output Tokens",
        f"{output_tokens:,}"
        if output_tokens is not None
        else "Unavailable"
    )

    c3.metric(
        "Tracked Cached Tokens",
        f"{cached_tokens:,}"
        if cached_tokens is not None
        else "Unavailable"
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "Cost Tracking Coverage",
        f'{summary.get("cost_coverage_percent", 0):.2f}%'
    )

    average_cost = summary.get(
        "average_estimated_cost_usd"
    )

    c2.metric(
        "Average Estimated Workflow Cost",
        f"${average_cost:.6f}"
        if average_cost is not None
        else "Pending"
    )

    st.caption(
        "Estimated expenditure covers only requests "
        "with sufficient model and token data. "
        "Unknown cache usage is priced without a "
        "cache discount."
    )

    st.write(
        "Requests with estimated costs:",
        summary.get("requests_with_cost_data", 0)
    )

    st.write(
        "Requests without estimated costs:",
        summary.get("requests_without_cost_data", 0)
    )

    cost = summary.get("estimated_cost_usd")

    if cost is None:

        st.metric(
            "Estimated API Cost",
            "Pending"
        )

        st.info(
            "Accurate cost estimation requires "
            "separate input and output token counts "
            "and applicable model pricing."
        )

    else:

        st.metric(
            "Estimated API Cost",
            f"${cost:.6f}"
        )

    st.write(
        "Requests with reported token data:",
        summary.get(
            "requests_with_token_data",
            0
        )
    )

    st.caption(
        "Reported tokens may not include every "
        "specialist model invocation. "
        "These metrics are not an official billing statement."
    )

    st.divider()

    # =====================================================
    # Historical execution records
    # =====================================================

    st.subheader("Persistent Execution History")

    limit = st.selectbox(
        "Number of recent records",
        [10, 25, 50, 100],
        index=2
    )

    history_success, history = api_request(
        "GET",
        f"/api/v1/monitoring/history?limit={limit}"
    )

    if not history_success:

        st.error(
            history.get(
                "detail",
                "Unable to retrieve execution history."
            )
        )

        return

    records = history.get("records", [])

    if not records:

        st.info(
            "No workflow telemetry has been recorded."
        )

        return

    dataframe = pd.DataFrame(records)

    dataframe["recorded_at"] = pd.to_datetime(
        dataframe["recorded_at"],
        utc=True,
        errors="coerce"
    )

    dataframe["latency_seconds"] = (
        dataframe["latency_ms"] / 1000
    )

    st.write(
        f"Displaying {len(dataframe)} recent executions."
    )

    st.dataframe(
        dataframe,
        hide_index=True,
        width="stretch"
    )

    chronological = dataframe.sort_values(
        "recorded_at"
    )

    st.subheader("Execution Latency Trend")

    st.line_chart(
        chronological.set_index(
            "recorded_at"
        )["latency_seconds"]
    )

    st.subheader("Token Consumption Trend")

    st.line_chart(
        chronological.set_index(
            "recorded_at"
        )["total_tokens"]
    )

    st.subheader("Specialist Utilization")

    utilization = (
        dataframe["selected_agent"]
        .fillna("Unassigned")
        .value_counts()
        .rename("Requests")
    )

    st.bar_chart(utilization)

    st.download_button(
        label="Export Telemetry CSV",
        data=dataframe.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="enterprise_llmops_telemetry.csv",
        mime="text/csv"
    )

    with st.expander(
        "Inspect raw monitoring summary"
    ):

        st.json(summary)

    st.caption(
        "Persistent telemetry survives Streamlit "
        "and FastAPI restarts. "
        "Monitoring currently covers agent-run requests."
    )