
import sys
import sqlite3
import asyncio

from pathlib import Path
from types import SimpleNamespace

import pytest

from fastapi import FastAPI, Depends
from fastapi.testclient import TestClient


ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "src"))


from llmops_monitor import LLMOpsMonitor

from workflow_usage import get_workflow_usage

from enterprise_security import Role

from api_observed import (
    WorkflowTelemetryMiddleware,
    require_monitoring_access,
)

import api_observed


# =========================================================
# Isolated telemetry environment
# =========================================================

@pytest.fixture
def monitor(tmp_path):

    return LLMOpsMonitor(
        tmp_path / "test_telemetry.db"
    )


def workflow_result(**overrides):

    result = {
        "thread_id": "synthetic-test-thread",
        "selected_agent": "mcp_agent",
        "status": "COMPLETED",
        "model_calls": 2,
        "tool_calls": 1,
        "total_tokens": 1217,
        "model": "gpt-4.1-mini",
        "input_tokens": 1169,
        "output_tokens": 48,
        "cached_input_tokens": None,
        "estimated_cost_usd": 0.0005444,
        "pricing_version": "2026-12-14",
        "cost_tracking_status": (
            "ESTIMATED_WITHOUT_CACHE_DISCOUNT"
        ),
        "payment_authorized": False,
    }

    result.update(overrides)

    return result


def workflow_state(**overrides):

    agent_result = {
        "model": "gpt-4.1-mini",
        "status": "COMPLETED",
        "input_tokens": 1169,
        "output_tokens": 48,
        "total_tokens": 1217,
    }

    agent_result.update(overrides)

    return {
        "selected_agent": "mcp_agent",
        "agent_result": agent_result
    }


# =========================================================
# Database initialization and migration
# =========================================================

# Test 1
def test_database_created(monitor):

    assert monitor.db_path.is_file()


# Test 2
def test_required_database_columns(monitor):

    with monitor.connection() as connection:

        columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(workflow_telemetry)"
            )
        }

    assert {
        "execution_id",
        "workflow_status",
        "input_tokens",
        "output_tokens",
        "cached_input_tokens",
        "estimated_cost_usd",
        "pricing_version",
        "cost_tracking_status",
    }.issubset(columns)


# Test 3
def test_legacy_database_migration(tmp_path):

    db_path = tmp_path / "legacy.db"

    connection = sqlite3.connect(db_path)

    try:

        connection.execute("""
            CREATE TABLE workflow_telemetry (
                execution_id TEXT PRIMARY KEY,
                recorded_at TEXT NOT NULL,
                thread_id TEXT,
                selected_agent TEXT,
                workflow_status TEXT NOT NULL,
                http_status INTEGER NOT NULL,
                latency_ms REAL NOT NULL,
                model_calls INTEGER,
                tool_calls INTEGER,
                total_tokens INTEGER
            )
        """)

        connection.execute("""
            INSERT INTO workflow_telemetry (
                execution_id,
                recorded_at,
                workflow_status,
                http_status,
                latency_ms,
                total_tokens
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            "legacy-record",
            "2026-12-14T12:00:00+00:00",
            "COMPLETED",
            200,
            6947.96,
            1204
        ))

        connection.commit()

    finally:

        connection.close()

    upgraded = LLMOpsMonitor(db_path)

    summary = upgraded.get_summary()

    assert summary["total_requests"] == 1

    assert summary["total_tokens"] == 1204

    assert summary["estimated_cost_usd"] is None

    assert summary["requests_without_cost_data"] == 1


# Test 4
def test_repeated_initialization_preserves_records(
    monitor
):

    monitor.record_execution(
        200,
        1000,
        workflow_result()
    )

    reopened = LLMOpsMonitor(
        monitor.db_path
    )

    assert reopened.get_summary()[
        "total_requests"
    ] == 1


# =========================================================
# Persistent telemetry recording
# =========================================================

# Test 5
def test_completed_workflow_recorded(monitor):

    execution_id = monitor.record_execution(
        200,
        12388.05,
        workflow_result()
    )

    assert execution_id

    record = monitor.get_recent_executions()[0]

    assert record["workflow_status"] == "COMPLETED"

    assert record["total_tokens"] == 1217


# Test 6
def test_unique_execution_identifiers(monitor):

    first = monitor.record_execution(
        200,
        1000,
        workflow_result()
    )

    second = monitor.record_execution(
        200,
        1000,
        workflow_result()
    )

    assert first != second


# Test 7
def test_sensitive_fields_not_persisted(monitor):

    result = workflow_result(
        user_query="Synthetic confidential query",
        final_answer="Synthetic confidential answer",
        access_token="synthetic-session-secret"
    )

    monitor.record_execution(
        200,
        1000,
        result
    )

    record = monitor.get_recent_executions()[0]

    assert "user_query" not in record

    assert "final_answer" not in record

    assert "access_token" not in record

    with monitor.connection() as connection:

        rows = connection.execute(
            "SELECT * FROM workflow_telemetry"
        ).fetchall()

    assert "synthetic-session-secret" not in str(
        [dict(row) for row in rows]
    )


# Test 8
def test_history_limit(monitor):

    for _ in range(5):

        monitor.record_execution(
            200,
            1000,
            workflow_result()
        )

    assert len(
        monitor.get_recent_executions(2)
    ) == 2


# =========================================================
# Operational metrics aggregation
# =========================================================

# Test 9
def test_empty_database_summary(monitor):

    summary = monitor.get_summary()

    assert summary["total_requests"] == 0

    assert summary["completed_workflows"] == 0

    assert summary["total_tokens"] == 0

    assert summary["estimated_cost_usd"] is None


# Test 10
def test_latency_aggregation(monitor):

    monitor.record_execution(
        200,
        1000,
        workflow_result()
    )

    monitor.record_execution(
        200,
        3000,
        workflow_result()
    )

    summary = monitor.get_summary()

    assert summary["average_latency_ms"] == 2000

    assert summary["maximum_latency_ms"] == 3000


# Test 11
def test_denied_and_failed_requests(monitor):

    monitor.record_execution(401, 10)

    monitor.record_execution(403, 20)

    monitor.record_execution(500, 30)

    summary = monitor.get_summary()

    assert summary["total_requests"] == 3

    assert summary["denied_requests"] == 2

    assert summary["failed_requests"] == 1


# Test 12
def test_completion_rate(monitor):

    monitor.record_execution(
        200,
        1000,
        workflow_result()
    )

    monitor.record_execution(403, 20)

    summary = monitor.get_summary()

    assert summary["completion_rate_percent"] == 50

    assert summary["payment_authorized"] is False


# =========================================================
# Detailed token and cost aggregation
# =========================================================

# Test 13
def test_detailed_token_aggregation(monitor):

    monitor.record_execution(
        200,
        1000,
        workflow_result()
    )

    summary = monitor.get_summary()

    assert summary["total_input_tokens"] == 1169

    assert summary["total_output_tokens"] == 48

    assert summary["total_tokens"] == 1217

    assert summary["total_cached_input_tokens"] is None


# Test 14
def test_partial_cost_coverage(monitor):

    monitor.record_execution(
        200,
        6947.96,
        {
            "status": "COMPLETED",
            "total_tokens": 1204
        }
    )

    monitor.record_execution(
        200,
        12388.05,
        workflow_result()
    )

    summary = monitor.get_summary()

    assert summary["total_tokens"] == 2421

    assert summary["cost_coverage_percent"] == 50

    assert summary["requests_with_cost_data"] == 1

    assert summary["requests_without_cost_data"] == 1

    assert summary["cost_tracking_status"] == (
        "PARTIAL_COST_COVERAGE"
    )


# Test 15
def test_cumulative_cost(monitor):

    for _ in range(2):

        monitor.record_execution(
            200,
            1000,
            workflow_result()
        )

    summary = monitor.get_summary()

    assert summary["estimated_cost_usd"] == (
        pytest.approx(0.0010888)
    )

    assert summary["average_estimated_cost_usd"] == (
        pytest.approx(0.0005444)
    )

    assert summary["cost_coverage_percent"] == 100


# Test 16
def test_zero_cost_is_known_cost(monitor):

    monitor.record_execution(
        200,
        100,
        workflow_result(
            input_tokens=0,
            output_tokens=0,
            cached_input_tokens=0,
            total_tokens=0,
            estimated_cost_usd=0
        )
    )

    summary = monitor.get_summary()

    assert summary["estimated_cost_usd"] == 0

    assert summary["requests_with_cost_data"] == 1

    assert summary["cost_coverage_percent"] == 100


# =========================================================
# Workflow usage extraction
# =========================================================

# Test 17
def test_live_workflow_cost_calculation():

    usage = get_workflow_usage(
        workflow_state()
    )

    assert usage["input_tokens"] == 1169

    assert usage["output_tokens"] == 48

    assert usage["estimated_cost_usd"] == (
        pytest.approx(0.0005444)
    )


# Test 18
def test_missing_usage_remains_unknown():

    usage = get_workflow_usage({
        "selected_agent": "rag_agent"
    })

    assert usage["estimated_cost_usd"] is None


# Test 19
def test_inconsistent_token_counts():

    usage = get_workflow_usage(
        workflow_state(
            total_tokens=999
        )
    )

    assert usage["estimated_cost_usd"] is None

    assert usage["cost_tracking_status"] == (
        "TOKEN_COUNTS_MISMATCH"
    )


# Test 20
def test_cached_tokens_discount():

    usage = get_workflow_usage(
        workflow_state(
            input_tokens=1000,
            output_tokens=200,
            cached_input_tokens=200,
            total_tokens=1200
        )
    )

    assert usage["estimated_cost_usd"] == (
        pytest.approx(0.00066)
    )


# =========================================================
# Monitoring authorization
# =========================================================

def make_access_app(role, monitor):

    from api_server import require_session

    app = FastAPI()

    def test_session():

        return {
            "identity": SimpleNamespace(
                role=role
            )
        }

    app.dependency_overrides[
        require_session
    ] = test_session

    @app.get("/monitoring/summary")
    def summary(
        session=Depends(
            require_monitoring_access
        )
    ):

        return monitor.get_summary()

    return app


# Test 21
def test_manager_monitoring_access(monitor):

    app = make_access_app(
        Role.MANAGER,
        monitor
    )

    with TestClient(app) as client:

        response = client.get(
            "/monitoring/summary"
        )

    assert response.status_code == 200


# Test 22
def test_admin_monitoring_access(monitor):

    app = make_access_app(
        Role.ADMIN,
        monitor
    )

    with TestClient(app) as client:

        response = client.get(
            "/monitoring/summary"
        )

    assert response.status_code == 200


# Test 23
def test_analyst_monitoring_denied(monitor):

    app = make_access_app(
        Role.ANALYST,
        monitor
    )

    with TestClient(app) as client:

        response = client.get(
            "/monitoring/summary"
        )

    assert response.status_code == 403


# Test 24
def test_viewer_monitoring_denied(monitor):

    app = make_access_app(
        Role.VIEWER,
        monitor
    )

    with TestClient(app) as client:

        response = client.get(
            "/monitoring/summary"
        )

    assert response.status_code == 403


# =========================================================
# Actual telemetry middleware integration
# =========================================================

# Test 25
def test_middleware_persists_workflow(
    monitor,
    monkeypatch
):

    monkeypatch.setattr(
        api_observed,
        "monitor",
        monitor
    )

    app = FastAPI()

    app.add_middleware(
        WorkflowTelemetryMiddleware
    )

    @app.post("/api/v1/agent/run")
    async def execute():

        return workflow_result()

    @app.get("/health")
    async def health():

        return {"status": "running"}

    with TestClient(app) as client:

        health_response = client.get(
            "/health"
        )

        assert health_response.status_code == 200

        response = client.post(
            "/api/v1/agent/run"
        )

        assert response.status_code == 200

    summary = monitor.get_summary()

    assert summary["total_requests"] == 1

    assert summary["completed_workflows"] == 1

    assert summary["total_tokens"] == 1217

    assert summary["estimated_cost_usd"] == (
        pytest.approx(0.0005444)
    )
