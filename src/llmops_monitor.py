import sqlite3

from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parent.parent

TELEMETRY_DATABASE = (
    ROOT / "data" / "llmops_telemetry.db"
)


class LLMOpsMonitor:

    def __init__(
        self,
        db_path=TELEMETRY_DATABASE
    ):

        self.db_path = Path(db_path)

        self.db_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.initialize_database()

    @contextmanager
    def connection(self):

        connection = sqlite3.connect(
            self.db_path,
            timeout=10
        )

        connection.row_factory = sqlite3.Row

        try:

            with connection:

                yield connection

        finally:

            connection.close()

    # =====================================================
    # Backward-compatible database initialization
    # =====================================================

    def initialize_database(self):

        with self.connection() as connection:

            connection.execute(
                "PRAGMA journal_mode=WAL"
            )

            connection.execute(
                "BEGIN IMMEDIATE"
            )

            connection.execute("""
                CREATE TABLE IF NOT EXISTS
                workflow_telemetry (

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

            existing_columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(workflow_telemetry)"
                )
            }

            new_columns = {
                "model": "TEXT",
                "input_tokens": "INTEGER",
                "output_tokens": "INTEGER",
                "cached_input_tokens": "INTEGER",
                "estimated_cost_usd": "REAL",
                "pricing_version": "TEXT",
                "cost_tracking_status": "TEXT"
            }

            for name, column_type in new_columns.items():

                if name not in existing_columns:

                    connection.execute(
                        f"ALTER TABLE workflow_telemetry "
                        f"ADD COLUMN {name} {column_type}"
                    )

            connection.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_telemetry_recorded_at
                ON workflow_telemetry(recorded_at)
            """)

    # =====================================================
    # Persistent workflow recording
    # =====================================================

    def record_execution(
        self,
        http_status,
        latency_ms,
        result=None
    ):

        result = result or {}

        if http_status in (401, 403):

            status = "ACCESS_DENIED"

        elif http_status >= 400:

            status = "REQUEST_FAILED"

        else:

            status = result.get(
                "status",
                "UNKNOWN"
            )

        record = {
            "execution_id": str(uuid4()),

            "recorded_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "thread_id": result.get(
                "thread_id"
            ),

            "selected_agent": result.get(
                "selected_agent"
            ),

            "workflow_status": status,

            "http_status": http_status,

            "latency_ms": round(
                latency_ms, 2
            ),

            "model_calls": result.get(
                "model_calls"
            ),

            "tool_calls": result.get(
                "tool_calls"
            ),

            "total_tokens": result.get(
                "total_tokens"
            ),

            "model": result.get(
                "model"
            ),

            "input_tokens": result.get(
                "input_tokens"
            ),

            "output_tokens": result.get(
                "output_tokens"
            ),

            "cached_input_tokens": result.get(
                "cached_input_tokens"
            ),

            "estimated_cost_usd": result.get(
                "estimated_cost_usd"
            ),

            "pricing_version": result.get(
                "pricing_version"
            ),

            "cost_tracking_status": result.get(
                "cost_tracking_status",
                "DETAILED_TOKEN_USAGE_REQUIRED"
            )
        }

        with self.connection() as connection:

            connection.execute("""
                INSERT INTO workflow_telemetry (

                    execution_id,
                    recorded_at,
                    thread_id,
                    selected_agent,
                    workflow_status,
                    http_status,
                    latency_ms,
                    model_calls,
                    tool_calls,
                    total_tokens,
                    model,
                    input_tokens,
                    output_tokens,
                    cached_input_tokens,
                    estimated_cost_usd,
                    pricing_version,
                    cost_tracking_status

                ) VALUES (

                    :execution_id,
                    :recorded_at,
                    :thread_id,
                    :selected_agent,
                    :workflow_status,
                    :http_status,
                    :latency_ms,
                    :model_calls,
                    :tool_calls,
                    :total_tokens,
                    :model,
                    :input_tokens,
                    :output_tokens,
                    :cached_input_tokens,
                    :estimated_cost_usd,
                    :pricing_version,
                    :cost_tracking_status

                )
            """, record)

        return record["execution_id"]

    # =====================================================
    # Operational and cost aggregation
    # =====================================================

    def get_summary(self):

        with self.connection() as connection:

            row = connection.execute("""
                SELECT

                    COUNT(*) AS total_requests,

                    SUM(
                        CASE WHEN workflow_status =
                        'COMPLETED' THEN 1 ELSE 0 END
                    ) AS completed_workflows,

                    SUM(
                        CASE WHEN workflow_status =
                        'ACCESS_DENIED' THEN 1 ELSE 0 END
                    ) AS denied_requests,

                    SUM(
                        CASE WHEN http_status >= 400
                        AND http_status NOT IN (401, 403)
                        THEN 1 ELSE 0 END
                    ) AS failed_requests,

                    SUM(
                        CASE WHEN http_status < 400
                        AND workflow_status != 'COMPLETED'
                        THEN 1 ELSE 0 END
                    ) AS other_workflows,

                    COALESCE(
                        AVG(latency_ms), 0
                    ) AS average_latency_ms,

                    COALESCE(
                        MAX(latency_ms), 0
                    ) AS maximum_latency_ms,

                    COALESCE(
                        SUM(model_calls), 0
                    ) AS total_model_calls,

                    COALESCE(
                        SUM(tool_calls), 0
                    ) AS total_tool_calls,

                    COALESCE(
                        SUM(total_tokens), 0
                    ) AS total_tokens,

                    COUNT(total_tokens)
                    AS requests_with_token_data,

                    SUM(input_tokens)
                    AS total_input_tokens,

                    SUM(output_tokens)
                    AS total_output_tokens,

                    SUM(cached_input_tokens)
                    AS total_cached_input_tokens,

                    SUM(estimated_cost_usd)
                    AS estimated_cost_usd,

                    COUNT(estimated_cost_usd)
                    AS requests_with_cost_data,

                    AVG(estimated_cost_usd)
                    AS average_estimated_cost_usd,

                    COUNT(cached_input_tokens)
                    AS requests_with_cache_data

                FROM workflow_telemetry
            """).fetchone()

        summary = dict(row)

        for key in (
            "completed_workflows",
            "denied_requests",
            "failed_requests",
            "other_workflows"
        ):

            summary[key] = summary[key] or 0

        total = summary["total_requests"]

        cost_records = summary[
            "requests_with_cost_data"
        ]

        summary["requests_without_cost_data"] = (
            total - cost_records
        )

        summary["completion_rate_percent"] = (
            round(
                summary["completed_workflows"]
                / total * 100,
                2
            )
            if total else 0
        )

        summary["cost_coverage_percent"] = (
            round(
                cost_records / total * 100,
                2
            )
            if total else 0
        )

        summary["average_latency_ms"] = round(
            summary["average_latency_ms"],
            2
        )

        for key in (
            "estimated_cost_usd",
            "average_estimated_cost_usd"
        ):

            if summary[key] is not None:

                summary[key] = round(
                    summary[key], 10
                )

        if cost_records == 0:

            tracking_status = (
                "DETAILED_TOKEN_USAGE_REQUIRED"
            )

        elif cost_records < total:

            tracking_status = (
                "PARTIAL_COST_COVERAGE"
            )

        else:

            tracking_status = (
                "ESTIMATED_COST_TRACKING"
            )

        summary["cost_tracking_status"] = (
            tracking_status
        )

        summary["payment_authorized"] = False

        return summary

    # =====================================================
    # Persistent execution history
    # =====================================================

    def get_recent_executions(self, limit=50):

        limit = max(
            1,
            min(int(limit), 100)
        )

        with self.connection() as connection:

            rows = connection.execute("""
                SELECT

                    recorded_at,
                    selected_agent,
                    workflow_status,
                    http_status,
                    latency_ms,
                    model_calls,
                    tool_calls,
                    total_tokens,
                    model,
                    input_tokens,
                    output_tokens,
                    cached_input_tokens,
                    estimated_cost_usd,
                    pricing_version,
                    cost_tracking_status

                FROM workflow_telemetry

                ORDER BY recorded_at DESC

                LIMIT ?
            """, (limit,)).fetchall()

        return [dict(row) for row in rows]