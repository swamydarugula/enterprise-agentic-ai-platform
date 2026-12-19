import json
import asyncio
import logging

from time import perf_counter

from fastapi import (
    Depends,
    HTTPException,
    Query
)

from api_server import (
    app,
    require_session
)

from enterprise_security import (
    Role,
    Permission
)

from llmops_monitor import LLMOpsMonitor


logger = logging.getLogger(
    "enterprise.llmops"
)

monitor = LLMOpsMonitor()


# =========================================================
# ASGI telemetry middleware
# =========================================================

class WorkflowTelemetryMiddleware:

    def __init__(self, app):

        self.app = app


    async def __call__(
        self,
        scope,
        receive,
        send
    ):

        if (
            scope["type"] != "http"
            or scope.get("method") != "POST"
            or scope.get("path") != "/api/v1/agent/run"
        ):

            await self.app(
                scope,
                receive,
                send
            )

            return

        started = perf_counter()

        status_code = 500

        response_body = bytearray()

        response_limit = 128 * 1024

        overflow = False


        async def monitored_send(message):

            nonlocal status_code
            nonlocal overflow

            if message["type"] == "http.response.start":

                status_code = message["status"]

            elif message["type"] == "http.response.body":

                chunk = message.get("body", b"")

                if (
                    len(response_body) + len(chunk)
                    <= response_limit
                    and not overflow
                ):

                    response_body.extend(chunk)

                else:

                    overflow = True

                    response_body.clear()

            await send(message)


        try:

            await self.app(
                scope,
                receive,
                monitored_send
            )

        finally:

            latency_ms = (
                perf_counter() - started
            ) * 1000

            result = {}

            if response_body and not overflow:

                try:

                    parsed = json.loads(
                        response_body
                    )

                    if isinstance(parsed, dict):

                        result = parsed

                except (
                    ValueError,
                    UnicodeDecodeError
                ):

                    pass

            try:

                await asyncio.to_thread(
                    monitor.record_execution,
                    status_code,
                    latency_ms,
                    result
                )

            except Exception:

                logger.warning(
                    "Workflow telemetry could not be saved."
                )


app.add_middleware(
    WorkflowTelemetryMiddleware
)


# =========================================================
# Monitoring authorization
# =========================================================

def require_monitoring_access(
    session=Depends(require_session)
):

    identity = session["identity"]

    if identity.role not in (
        Role.MANAGER,
        Role.ADMIN
    ):

        raise HTTPException(
            status_code=403,
            detail="Monitoring access denied."
        )

    return session


# =========================================================
# Persistent monitoring endpoints
# =========================================================

@app.get("/api/v1/monitoring/summary")
async def monitoring_summary(
    session=Depends(
        require_monitoring_access
    )
):

    return await asyncio.to_thread(
        monitor.get_summary
    )


@app.get("/api/v1/monitoring/history")
async def monitoring_history(
    limit: int = Query(
        default=50,
        ge=1,
        le=100
    ),
    session=Depends(
        require_monitoring_access
    )
):

    records = await asyncio.to_thread(
        monitor.get_recent_executions,
        limit
    )

    return {
        "records": records,
        "record_count": len(records),
        "payment_authorized": False
    }