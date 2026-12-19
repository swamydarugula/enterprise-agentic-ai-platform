from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import (
    FastAPI,
    HTTPException,
    Depends,
    Request,
)

from fastapi.security import (
    HTTPBearer,
    HTTPAuthorizationCredentials,
)

from pydantic import BaseModel, Field

from enterprise_security import (
    Role,
    IdentityStore,
    SecurityAuditLog,
)

from enterprise_security_v3 import (
    EnterpriseSecurityGatewayV22,
    redact_sensitive_data_v22,
)

from secure_enterprise_supervisor_v22 import (
    SecureEnterpriseSupervisorV22,
    SAMPLE_PDF,
)


ROOT = Path(__file__).resolve().parent.parent

API_VERSION = "1.0.0"

SECURITY_VERSION = "2.2"

bearer_scheme = HTTPBearer(auto_error=False)


# =========================================================
# Application lifecycle
# =========================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    store = IdentityStore()

    audit = SecurityAuditLog(
        ROOT / "data" / "api_security_audit.db"
    )

    gateway = EnterpriseSecurityGatewayV22(
        store,
        audit
    )

    supervisor = SecureEnterpriseSupervisorV22(
        gateway,
        checkpoint_database=(
            ROOT / "data" / "api_checkpoints.db"
        )
    )

    app.state.store = store
    app.state.gateway = gateway
    app.state.supervisor = supervisor

    print("\n" + "=" * 60)
    print("ENTERPRISE AGENTIC AI PLATFORM API")
    print("LOCAL DEVELOPMENT IDENTITIES")
    print("=" * 60)

    for role in (
        Role.VIEWER,
        Role.ANALYST,
        Role.MANAGER
    ):

        user_id = f"demo_{role.value.lower()}"

        credential = store.provision_user(
            user_id,
            role
        )

        print(f"\nUsername: {user_id}")
        print(f"Role: {role.value}")
        print(f"Temporary credential: {credential}")

    print("\nLocal API: http://127.0.0.1:8000")
    print("Swagger UI: http://127.0.0.1:8000/docs")
    print("=" * 60)

    yield


app = FastAPI(
    title="Enterprise Agentic AI Platform",
    description=(
        "Secure agentic AI orchestration with LangGraph, "
        "MCP, hybrid RAG and human oversight."
    ),
    version=API_VERSION,
    lifespan=lifespan,
)


# =========================================================
# API request schemas
# =========================================================

class LoginRequest(BaseModel):

    user_id: str = Field(
        min_length=1,
        max_length=80
    )

    credential: str = Field(
        min_length=1,
        max_length=512
    )


class AgentRequest(BaseModel):

    request_type: Literal[
        "AUTO",
        "MCP",
        "POLICY",
        "INVOICE"
    ] = "AUTO"

    user_query: str = Field(
        default="",
        max_length=2000
    )


class ReviewRequest(BaseModel):

    decision: Literal[
        "APPROVE",
        "REJECT",
        "INVESTIGATE"
    ]

    comments: str = Field(
        min_length=1,
        max_length=2000
    )


# =========================================================
# Authentication dependency
# =========================================================

def require_session(
    request: Request,
    credentials: HTTPAuthorizationCredentials = Depends(
        bearer_scheme
    )
):

    if credentials is None:

        raise HTTPException(
            status_code=401,
            detail="Authentication required.",
            headers={
                "WWW-Authenticate": "Bearer"
            }
        )

    token = credentials.credentials

    try:

        identity = (
            request.app.state.store.resolve_session(
                token
            )
        )

    except PermissionError:

        raise HTTPException(
            status_code=401,
            detail="Invalid or expired session."
        )

    return {
        "token": token,
        "identity": identity
    }


# =========================================================
# Safe API response formatting
# =========================================================

def safe_text(value):

    if not isinstance(value, str):
        return ""

    return redact_sensitive_data_v22(
        value
    )["redacted_text"]


def format_workflow_response(
    state,
    thread_id=None,
    pending_review=None,
    saved_checkpoints=None
):

    if state.get("payment_authorized") is not False:

        raise HTTPException(
            status_code=500,
            detail="Financial safety check failed."
        )

    return {
        **__import__(
            "workflow_usage"
        ).get_workflow_usage(state),

        "thread_id": thread_id,
        "security_version": SECURITY_VERSION,

        "status": state.get(
            "status",
            "UNKNOWN"
        ),

        "selected_agent": state.get(
            "selected_agent"
        ),

        "final_answer": safe_text(
            state.get("final_answer", "")
        ),

        "review_required": bool(
            state.get("review_required")
            or pending_review
        ),

        "allowed_review_decisions": (
            pending_review.get(
                "allowed_decisions", []
            )
            if isinstance(pending_review, dict)
            else []
        ),

        "model_calls": state.get(
            "model_calls", 0
        ),

        "tool_calls": state.get(
            "tool_calls", 0
        ),

        "total_tokens": state.get(
            "total_tokens", 0
        ),

        "saved_checkpoints": saved_checkpoints,

        "payment_authorized": False
    }


# =========================================================
# Public health endpoint
# =========================================================

@app.get("/health")
async def health():

    return {
        "application": (
            "Enterprise Agentic AI Platform"
        ),
        "status": "running",
        "api_version": API_VERSION,
        "security_version": SECURITY_VERSION,
        "payment_authorized": False
    }


# =========================================================
# Authentication endpoints
# =========================================================

@app.post("/api/v1/auth/login")
async def login(
    payload: LoginRequest,
    request: Request
):

    gateway = request.app.state.gateway

    try:

        token = gateway.authenticate(
            payload.user_id,
            payload.credential
        )

        identity = (
            request.app.state.store.resolve_session(
                token
            )
        )

    except PermissionError:

        raise HTTPException(
            status_code=401,
            detail="Invalid credentials."
        )

    return {
        "access_token": token,
        "token_type": "bearer",
        "user_id": identity.user_id,
        "role": identity.role.value
    }


@app.get("/api/v1/auth/me")
async def current_user(
    session=Depends(require_session)
):

    identity = session["identity"]

    return {
        "user_id": identity.user_id,
        "role": identity.role.value,
        "security_version": SECURITY_VERSION
    }


@app.post("/api/v1/auth/logout")
async def logout(
    request: Request,
    session=Depends(require_session)
):

    request.app.state.store.revoke_session(
        session["token"]
    )

    return {
        "status": "LOGGED_OUT"
    }


# =========================================================
# Role-filtered tool discovery
# =========================================================

@app.get("/api/v1/tools")
async def permitted_tools(
    request: Request,
    session=Depends(require_session)
):

    tools = (
        request.app.state.gateway
        .discover_permitted_tools(
            session["token"]
        )
    )

    return {
        "role": session[
            "identity"
        ].role.value,

        "permitted_tools": tools,

        "tool_count": len(tools),

        "payment_authorized": False
    }


# =========================================================
# Secure agent execution
# =========================================================

@app.post("/api/v1/agent/run")
async def run_agent(
    payload: AgentRequest,
    request: Request,
    session=Depends(require_session)
):

    supervisor = (
        request.app.state.supervisor
    )

    if (
        payload.request_type != "INVOICE"
        and not payload.user_query.strip()
    ):

        raise HTTPException(
            status_code=400,
            detail="A query is required."
        )

    pdf_path = (
        str(SAMPLE_PDF)
        if payload.request_type == "INVOICE"
        else ""
    )

    try:

        result = await supervisor.start_request(
            session_token=session["token"],
            request_type=payload.request_type,
            user_query=payload.user_query,
            pdf_path=pdf_path
        )

        return format_workflow_response(
            state=result["state"],
            thread_id=result["thread_id"],
            pending_review=result.get(
                "pending_review"
            ),
            saved_checkpoints=result.get(
                "saved_checkpoints"
            )
        )

    except HTTPException:

        raise

    except PermissionError:

        raise HTTPException(
            status_code=403,
            detail=(
                "Request denied by enterprise security."
            )
        )

    except ValueError:

        raise HTTPException(
            status_code=400,
            detail="Invalid request."
        )

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Agent execution failed."
        )


# =========================================================
# Authenticated human review
# =========================================================

@app.post("/api/v1/review/{thread_id}")
async def submit_review(
    thread_id: str,
    payload: ReviewRequest,
    request: Request,
    session=Depends(require_session)
):

    try:

        state = await (
            request.app.state.supervisor.submit_review(
                session_token=session["token"],
                thread_id=thread_id,
                decision=payload.decision,
                comments=payload.comments
            )
        )

        return format_workflow_response(
            state=state,
            thread_id=thread_id
        )

    except HTTPException:

        raise

    except PermissionError:

        raise HTTPException(
            status_code=403,
            detail="Review permission denied."
        )

    except ValueError:

        raise HTTPException(
            status_code=400,
            detail=(
                "Invalid thread or no pending review."
            )
        )

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Review execution failed."
        )