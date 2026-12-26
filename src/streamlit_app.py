
import time
import httpx
import streamlit as st
import os


# =========================================================
# Application configuration
# =========================================================

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
)

st.set_page_config(
    page_title="Enterprise Agentic AI Platform",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# Enterprise dashboard styling
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: #e2e8f0;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

[data-testid="stMetric"] {
    background-color: #172033;
    border: 1px solid #293548;
    border-radius: 12px;
    padding: 18px;
}

[data-testid="stMetricValue"] {
    color: #60a5fa;
}

.stButton > button {
    border-radius: 8px;
    font-weight: 600;
}

h1, h2, h3 {
    color: #f8fafc;
}

.enterprise-header {
    background: linear-gradient(
        110deg, #172554, #172033
    );
    padding: 26px;
    border: 1px solid #334155;
    border-radius: 14px;
    margin-bottom: 24px;
}

.enterprise-header h1 {
    font-size: 32px;
    margin: 0;
}

.enterprise-header p {
    color: #94a3b8;
    margin-top: 10px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# Session management
# =========================================================

DEFAULT_STATE = {
    "access_token": None,
    "user_id": None,
    "role": None,
    "history": [],
    "last_result": None,
}


for key, value in DEFAULT_STATE.items():

    if key not in st.session_state:

        st.session_state[key] = value


def clear_session():

    st.session_state.access_token = None

    st.session_state.user_id = None

    st.session_state.role = None

    st.session_state.history = []

    st.session_state.last_result = None


# =========================================================
# FastAPI communication
# =========================================================

def api_request(
    method,
    endpoint,
    payload=None,
    authenticated=True
):

    headers = {}

    if authenticated:

        token = st.session_state.access_token

        if not token:

            return False, {
                "detail": "Authentication required."
            }

        headers["Authorization"] = (
            f"Bearer {token}"
        )

    try:

        response = httpx.request(
            method,
            f"{API_URL}{endpoint}",
            json=payload,
            headers=headers,
            timeout=180.0
        )

        try:

            result = response.json()

        except ValueError:

            result = {
                "detail": "Invalid backend response."
            }

        if response.status_code == 401:

            if authenticated:

                clear_session()

                st.warning(
                    "Your session has expired. "
                    "Please sign in again."
                )

                st.rerun()

        return response.is_success, result

    except httpx.TimeoutException:

        return False, {
            "detail": "Backend request timed out. "
                      "The workflow may still be running."
        }

    except httpx.RequestError:

        return False, {
            "detail": "Cannot connect to FastAPI. "
                      "Check Terminal 1."
        }


# =========================================================
# Application header
# =========================================================

st.markdown("""
<div class="enterprise-header">
    <h1>Enterprise Agentic AI Platform</h1>
    <p>
        Intelligent Financial Operations |
        LangGraph • MCP • Hybrid RAG • Security V2.2
    </p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# Backend health verification
# =========================================================

healthy, health = api_request(
    "GET",
    "/health",
    authenticated=False
)


if not healthy:

    st.error(
        "FastAPI backend is unavailable. "
        "Start the API server in Terminal 1."
    )

    st.stop()


# =========================================================
# Login interface
# =========================================================

if not st.session_state.access_token:

    left, center, right = st.columns(
        [1, 2, 1]
    )

    with center:

        st.subheader("Secure Enterprise Login")

        st.caption(
            "Use the temporary credentials generated "
            "in the FastAPI terminal."
        )

        with st.form("login_form"):

            user_id = st.text_input(
                "Username",
                placeholder="demo_analyst"
            )

            credential = st.text_input(
                "Temporary credential",
                type="password"
            )

            submitted = st.form_submit_button(
                "Sign in",
                width="stretch",
                type="primary"
            )

        if submitted:

            if not user_id.strip() or not credential:

                st.warning(
                    "Enter your username and credential."
                )

            else:

                success, result = api_request(
                    "POST",
                    "/api/v1/auth/login",
                    {
                        "user_id": user_id.strip(),
                        "credential": credential
                    },
                    authenticated=False
                )

                if success:

                    st.session_state.access_token = (
                        result["access_token"]
                    )

                    st.session_state.user_id = (
                        result["user_id"]
                    )

                    st.session_state.role = (
                        result["role"]
                    )

                    st.rerun()

                else:

                    st.error(
                        result.get(
                            "detail",
                            "Authentication failed."
                        )
                    )

        st.divider()

        st.caption(
            "Local development environment. "
            "No real payment execution is supported."
        )

    st.stop()


# =========================================================
# Verify active authenticated identity
# =========================================================

identity_ok, identity = api_request(
    "GET",
    "/api/v1/auth/me"
)

if not identity_ok:

    st.error("Unable to verify your identity.")

    st.stop()

st.session_state.user_id = identity["user_id"]

st.session_state.role = identity["role"]

role = st.session_state.role


# =========================================================
# Sidebar navigation
# =========================================================

with st.sidebar:

    st.title("Enterprise AI")

    st.success("Backend Online")

    st.divider()

    st.caption("AUTHENTICATED IDENTITY")

    st.write(
        st.session_state.user_id
    )

    st.info(f"Role: {role}")

    pages = [
        "Overview",
        "AI Assistant",
    ]

    if role in [
        "ANALYST",
        "MANAGER",
        "ADMIN"
    ]:

        pages.append("Invoice Processing")

    if role in [
        "MANAGER",
        "ADMIN"
    ]:

        pages.append("Human Review")

    pages.extend([
        "Monitoring",
        "Security"
    ])

    page = st.radio(
        "Workspace",
        pages
    )

    st.divider()

    st.caption("SYSTEM INFORMATION")

    st.write(
        f'API: {health.get("api_version")}'
    )

    st.write(
        f'Security: {health.get("security_version")}'
    )

    st.write("Payment execution: Disabled")

    if st.button(
        "Logout",
        width="stretch"
    ):

        success, result = api_request(
            "POST",
            "/api/v1/auth/logout"
        )

        clear_session()

        st.rerun()


# =========================================================
# Workflow execution helper
# =========================================================

def execute_workflow(
    request_type,
    query=""
):

    started = time.perf_counter()

    with st.spinner(
        "Executing secure enterprise workflow..."
    ):

        success, result = api_request(
            "POST",
            "/api/v1/agent/run",
            {
                "request_type": request_type,
                "user_query": query
            }
        )

    latency = round(
        (time.perf_counter() - started),
        2
    )

    if not success:

        st.error(
            result.get(
                "detail",
                "Workflow execution failed."
            )
        )

        return

    if result.get("payment_authorized") is not False:

        st.error(
            "Financial safety verification failed."
        )

        return

    result["client_latency_seconds"] = latency

    result["request_type"] = request_type

    st.session_state.last_result = result

    st.session_state.history.append(result)

    display_result(result)


# =========================================================
# Workflow response presentation
# =========================================================

def display_result(result):

    st.divider()

    status = result.get(
        "status",
        "UNKNOWN"
    )

    if status == "COMPLETED":

        st.success(
            f"Workflow status: {status}"
        )

    elif result.get("review_required"):

        st.warning(
            f"Workflow status: {status}"
        )

    else:

        st.info(
            f"Workflow status: {status}"
        )

    st.subheader("Enterprise AI Response")

    st.text(
        result.get(
            "final_answer",
            "No answer returned."
        )
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Model Calls",
        result.get("model_calls", 0)
    )

    c2.metric(
        "MCP Calls",
        result.get("tool_calls", 0)
    )

    c3.metric(
        "Total Tokens",
        result.get("total_tokens", 0)
    )

    c4.metric(
        "Client Latency",
        f'{result.get("client_latency_seconds", 0)}s'
    )

    st.write(
        "Selected specialist:",
        result.get("selected_agent")
    )

    st.write(
        "Saved checkpoints:",
        result.get("saved_checkpoints")
    )

    st.success(
        "Payment authorized: False"
    )

    if result.get("review_required"):

        st.warning(
            "This workflow requires human review."
        )

    if result.get("thread_id"):

        st.caption("Workflow thread ID")

        st.code(
            result["thread_id"],
            language=None
        )

    if result.get("allowed_review_decisions"):

        st.write(
            "Allowed review decisions:",
            result["allowed_review_decisions"]
        )

    with st.expander(
        "Inspect workflow response"
    ):

        st.json(result)


# =========================================================
# Overview page
# =========================================================

if page == "Overview":

    st.header("Enterprise Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Verified Regression Tests",
        "356 / 356"
    )

    c2.metric(
        "MCP Transport Tests (Subset)",
        "20 / 20"
    )

    c3.metric(
        "Security Version",
        health.get("security_version", "N/A")
    )

    c4.metric(
        "API Version",
        health.get("api_version", "N/A")
    )

    st.caption(
        "Test counts represent the last verified "
        "development milestone, not live test execution."
    )

    st.divider()

    st.subheader("Platform Capabilities")

    left, right = st.columns(2)

    with left:

        st.info("Multi-Agent Orchestration")

        st.write(
            "Intelligent specialist selection using "
            "LangGraph and persistent workflow state."
        )

        st.info("Model Context Protocol")

        st.write(
            "Local MCP tool discovery and "
            "authorized tool invocation."
        )

    with right:

        st.info("Hybrid Retrieval-Augmented Generation")

        st.write(
            "Semantic and keyword retrieval "
            "for enterprise policy analysis."
        )

        st.info("Enterprise Security")

        st.write(
            "Authenticated sessions, role-based "
            "authorization, screening and audit records."
        )

    st.divider()

    st.subheader("Your Current Permissions")

    success, result = api_request(
        "GET",
        "/api/v1/tools"
    )

    if success:

        for tool in result.get(
            "permitted_tools", []
        ):

            st.write(f"• {tool}")

    else:

        st.error(
            result.get(
                "detail",
                "Permission lookup failed."
            )
        )


# =========================================================
# AI Assistant page
# =========================================================

elif page == "AI Assistant":

    st.header("Enterprise AI Assistant")

    st.caption(
        "Submit financial policy or invoice queries "
        "to the secure enterprise supervisor."
    )

    st.info(
        "Live AI requests may consume OpenAI API credits."
    )

    request_type = st.selectbox(
        "Agent routing",
        [
            "AUTO",
            "MCP",
            "POLICY"
        ]
    )

    query = st.text_area(
        "Enter your enterprise query",
        value="",
        placeholder=(
            "Find invoice INV-1001 and report "
            "its registered amount."
        ),
        max_chars=2000,
        height=140
    )

    if st.button(
        "Execute AI Workflow",
        type="primary",
        width="stretch"
    ):

        if not query.strip():

            st.warning(
                "Please enter a query."
            )

        else:

            execute_workflow(
                request_type,
                query.strip()
            )

    if st.session_state.last_result:

        with st.expander(
            "Most recent workflow"
        ):

            st.json(
                st.session_state.last_result
            )


# =========================================================
# Invoice processing page
# =========================================================

elif page == "Invoice Processing":

    st.header("Intelligent Invoice Processing")

    st.warning(
        "This prototype processes only the existing "
        "synthetic sample invoice. "
        "Real financial documents are not supported."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Sample Invoice", "INV-1001")

    c2.metric("Sample Amount", "$270.00")

    c3.metric("Currency", "USD")

    st.write(
        "Processing includes extraction, validation, "
        "duplicate detection, policy analysis "
        "and human oversight."
    )

    if st.button(
        "Process Sample Invoice",
        type="primary",
        width="stretch"
    ):

        execute_workflow(
            "INVOICE",
            ""
        )


# =========================================================
# Authenticated human review page
# =========================================================

elif page == "Human Review":

    st.header("Authenticated Human Review")

    st.info(
        "Only authorized reviewers may submit decisions. "
        "Self-review is prohibited by the backend."
    )

    with st.form("review_form"):

        thread_id = st.text_input(
            "Workflow thread ID"
        )

        decision = st.selectbox(
            "Review decision",
            [
                "INVESTIGATE",
                "REJECT",
                "APPROVE"
            ]
        )

        comments = st.text_area(
            "Review comments",
            max_chars=2000
        )

        submitted = st.form_submit_button(
            "Submit Authenticated Review",
            type="primary",
            width="stretch"
        )

    if submitted:

        from uuid import UUID

        try:

            valid_thread_id = str(
                UUID(thread_id.strip())
            )

        except ValueError:

            st.error("Invalid workflow thread ID.")

            st.stop()

        if not comments.strip():

            st.warning(
                "Review comments are required."
            )

        else:

            started = time.perf_counter()

            success, result = api_request(
                "POST",
                f"/api/v1/review/{valid_thread_id}",
                {
                    "decision": decision,
                    "comments": comments.strip()
                }
            )

            if success:

                result["client_latency_seconds"] = round(
                    time.perf_counter() - started,
                    2
                )

                result["request_type"] = "REVIEW"

                st.session_state.history.append(
                    result
                )

                st.session_state.last_result = (
                    result
                )

                display_result(result)

            else:

                st.error(
                    result.get(
                        "detail",
                        "Review submission failed."
                    )
                )


# =========================================================
# Session-level monitoring page
# =========================================================

elif page == "Monitoring":

    from monitoring_dashboard import (
        render_monitoring_dashboard
    )

    render_monitoring_dashboard(
        api_request,
        role
    )


elif page == "Security":

    st.header("Enterprise Security")

    c1, c2, c3 = st.columns(3)

    c1.metric("Security Version", "2.2")

    c2.metric("Authenticated Role", role)

    c3.metric("Payment Execution", "Disabled")

    st.subheader("Implemented Security Controls")

    controls = [
        "Authenticated session verification",
        "Role-based access control",
        "Contextual query screening",
        "Unicode-aware sensitive data redaction",
        "Per-invocation MCP authorization",
        "Authenticated human review",
        "Self-review prevention",
        "Persistent workflow checkpoints",
        "Security audit recording"
    ]

    for control in controls:

        st.write(f"✓ {control}")

    st.divider()

    st.subheader("Authorized MCP Tools")

    success, result = api_request(
        "GET",
        "/api/v1/tools"
    )

    if success:

        st.json(
            result.get(
                "permitted_tools", []
            )
        )

    st.warning(
        "Local prototype only. Production identity "
        "management, rate limiting, TLS, tenant isolation "
        "and server-side authorization require "
        "additional hardening."
    )


# =========================================================
# Application footer
# =========================================================

st.divider()

st.caption(
    "Enterprise Agentic AI Platform | "
    "Local Development Edition | "
    "Built with FastAPI, Streamlit, LangGraph and MCP"
)
