
# Enterprise Agentic AI Platform

![CI](https://github.com/swamydarugula/enterprise-agentic-ai-platform/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![Tests](https://img.shields.io/badge/Tests-356%20Passed-brightgreen)
![Docker](https://img.shields.io/badge/Docker-Validated-blue)
![Security](https://img.shields.io/badge/Security-v2.2-green)

## Overview

An enterprise-oriented agentic AI platform for intelligent financial
operations, combining multi-agent orchestration, hybrid retrieval-augmented
generation (RAG), Model Context Protocol (MCP), human-in-the-loop governance,
persistent workflow execution, security controls and LLMOps observability.

The platform demonstrates how autonomous AI workflows can operate within
defined business policies, deterministic financial controls and human
approval boundaries.

## Business Problem

Enterprise invoice processing involves fragmented information,
manual validation, complex approval policies, duplicate submissions,
and limited visibility into AI-driven decisions.

This platform addresses these challenges through:

- Intelligent invoice extraction and validation
- Policy-grounded AI recommendations
- Dynamic specialist agent routing
- Approval threshold evaluation
- Duplicate invoice detection
- Human review and exception handling
- Persistent execution and operational monitoring

## System Architecture

The following diagram provides a high-level conceptual view of the
platform's major components and workflow relationships.

```mermaid
flowchart TD
    U[User] --> UI[Streamlit Dashboard]
    UI --> API[FastAPI Gateway]
    API --> SEC[Security and Governance]
    SEC --> SUP[LangGraph Supervisor]

    SUP --> MCP[MCP Specialist]
    SUP --> RAG[Hybrid RAG Specialist]
    SUP --> INV[Invoice Processing Specialist]

    MCP --> TOOLS[Enterprise MCP Tools]
    RAG --> KB[Policy Knowledge Base]
    INV --> VAL[Validation and Compliance]

    TOOLS --> DB[(SQLite Registry)]
    VAL --> DB
    VAL --> HITL[Human Review]

    SUP --> CP[(Persistent Checkpoints)]
    API --> OBS[LLMOps Telemetry]
    OBS --> TEL[(Telemetry Database)]
    TEL -. Monitoring data via API .-> UI
```

## Core Capabilities

| Capability | Implementation |
|---|---|
| Agent orchestration | LangGraph supervisor architecture |
| Large language model | OpenAI GPT-4.1-mini |
| Knowledge retrieval | Semantic and lexical hybrid retrieval |
| Embeddings | Sentence Transformers |
| Vector database | ChromaDB |
| Tool integration | Model Context Protocol |
| Document processing | Python, PyPDF, Pydantic |
| Persistence | SQLite and workflow checkpointing |
| Reliability | Idempotency and workflow recovery |
| Human governance | Human-in-the-loop approval workflows |
| Security | RBAC, input screening, redaction and auditing |
| Backend | FastAPI |
| Frontend | Streamlit |
| Observability | Token, latency and estimated cost monitoring |
| Containerization | Docker and Docker Compose |
| Continuous integration | GitHub Actions |
| Automated testing | Pytest |

## Application Demonstration

The following screenshots demonstrate the platform's local,
containerized application environment.

### 1. Enterprise Platform Overview

A centralized interface for accessing enterprise AI capabilities,
financial workflows, human review, operational monitoring and security.

![Enterprise Platform Overview](docs/screenshots/01-platform-overview.jpg)

### 2. Agentic AI Assistant

Natural language interaction through intelligent specialist routing,
policy-grounded recommendations and enterprise MCP tool integration.

![Agentic AI Assistant](docs/screenshots/02-ai-assistant.jpg)

### 3. Intelligent Invoice Processing

Invoice document extraction, structured validation,
policy evaluation and financial governance.

![Invoice Processing](docs/screenshots/03-invoice-processing.jpg)

### 4. Human-in-the-Loop Governance

Human review and approval boundaries for controlled financial
decision-making and exception handling.

![Human Review](docs/screenshots/04-human-review.jpg)

### 5. LLMOps and Cost Monitoring

Operational telemetry, execution latency, token consumption,
estimated API costs and persistent workflow execution history.

![LLMOps Monitoring](docs/screenshots/05-llmops-monitoring.jpg)

### 6. Enterprise Security and Governance

Authenticated identities, role-based access controls,
security policies and financial safeguards.

![Security and Governance](docs/screenshots/06-security-governance.jpg)

### 7. Automated CI Validation

Successful GitHub Actions validation demonstrating 356 passing
automated regression tests in a Linux Docker environment.

![GitHub Actions CI Validation](docs/screenshots/07-ci-validation.jpg)

[View GitHub Actions Workflow](https://github.com/swamydarugula/enterprise-agentic-ai-platform/actions)

## Engineering Validation

### Cross-Platform Regression Testing

| Metric | Windows | Linux Docker CI |
|---|---:|---:|
| Tests passed | 356 | 356 |
| Tests failed | 0 | 0 |
| Pass rate | 100% | 100% |
| Execution time | 124.35s | 24.49s |

These results represent verified test runs in the respective
local Windows and GitHub-hosted Linux environments.

### GitHub Actions

The validated CI pipeline includes:

1. Repository checkout
2. Docker environment verification
3. Docker Compose configuration validation
4. Application image build
5. Python dependency compatibility checks
6. Network-isolated automated regression testing
7. Backend and frontend container startup
8. Application health checks
9. Container cleanup

Recorded successful CI execution: **3 minutes 47 seconds**.

[View Successful CI Validation](https://github.com/swamydarugula/enterprise-agentic-ai-platform/actions/runs/50536178734)

## LLMOps Monitoring

The monitoring dashboard records:

- Workflow completion and failure rates
- Model invocations
- MCP tool calls
- Input and output token usage
- Estimated API expenditure
- Execution latency
- Specialist utilization
- Persistent workflow execution history

### Observed Demonstration Metrics

| Metric | Observed result |
|---|---:|
| Completed workflows | 2/2 |
| Completion rate | 100% |
| Average server latency | 7.71 seconds |
| Model calls | 6 |
| MCP tool calls | 4 |
| Total reported tokens | 4,146 |
| Combined estimated cost | $0.001906 |
| Average estimated workflow cost | $0.000953 |
| Cost tracking coverage | 100% |

These historical metrics represent two demonstration executions,
not a production performance benchmark or official API billing statement.

Reported token usage may not include every model invocation.
Cost tracking coverage applies to the observed requests.

## Security and Financial Governance

The platform implements:

- Role-based access controls
- Session authentication and revocation
- Tool-level authorization
- Contextual input screening
- Sensitive data redaction
- Persistent security audit records
- Human approval boundaries
- Duplicate invoice and operation protection

**Payment execution is deliberately disabled.**

Security evaluations use synthetic test scenarios and do not constitute
a comprehensive independent penetration test or compliance certification.

The application is intended for local engineering demonstrations
and requires additional security hardening before production exposure.

## Getting Started

### Prerequisites

- Docker Desktop or Docker Engine
- Docker Compose
- Git
- OpenAI API key for live AI demonstrations

### Clone the Repository

Repository access is required while the project remains private.

```bash
git clone https://github.com/swamydarugula/enterprise-agentic-ai-platform.git
cd enterprise-agentic-ai-platform
```

Create a local `.env` file containing:

```env
OPENAI_API_KEY=your_api_key_here
```

Never commit this file or expose your API key.

### Build and Start

```bash
docker compose build backend
docker compose up -d --wait --wait-timeout 240
```

Initialize the synthetic invoice registry:

```bash
docker compose exec backend python src/enterprise_database.py
```

### Access the Application

| Service | URL |
|---|---|
| Streamlit dashboard | http://localhost:8501 |
| FastAPI documentation | http://localhost:8000/docs |
| Backend health | http://localhost:8000/health |

Retrieve temporary demonstration credentials from the backend
startup logs:

```bash
docker compose logs --tail=100 backend
```

These credentials are intended for local demonstrations.
Do not publish or share them.

### Stop the Application

```bash
docker compose stop
```

Persistent Docker volumes retain operational data across restarts.

## Project Structure

```text
enterprise-agentic-ai-platform/
├── .github/
│   └── workflows/
│       └── ci.yml
├── .streamlit/
│   └── config.toml
├── src/
│   ├── api_server.py
│   ├── api_observed.py
│   ├── enterprise_mcp_supervisor.py
│   ├── mcp_agent.py
│   ├── mcp_client.py
│   ├── mcp_server.py
│   ├── rag_engine.py
│   ├── hybrid_retriever.py
│   ├── resilient_supervisor.py
│   ├── human_review_workflow.py
│   ├── secure_enterprise_supervisor_v22.py
│   ├── llmops_monitor.py
│   ├── token_cost_calculator.py
│   └── streamlit_app.py
├── tests/
├── data/
│   └── sample_invoice.pdf
├── docs/
│   ├── invoice_policy.txt
│   └── screenshots/
│       ├── 01-platform-overview.jpg
│       ├── 02-ai-assistant.jpg
│       ├── 03-invoice-processing.jpg
│       ├── 04-human-review.jpg
│       ├── 05-llmops-monitoring.jpg
│       ├── 06-security-governance.jpg
│       └── 07-ci-validation.jpg
├── .dockerignore
├── .gitattributes
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── requirements-docker.txt
└── README.md
```

## Current Scope and Future Improvements

This project is a containerized engineering portfolio implementation,
not a production-certified financial system.

Future improvements include:

- Enterprise SSO and external identity management
- PostgreSQL-backed persistence
- Multi-tenant isolation
- Distributed observability and tracing
- Expanded adversarial security evaluation
- Comprehensive model-level usage accounting
- Cloud deployment and infrastructure as code
- Kubernetes-based orchestration
- Load testing and scalability benchmarking
- Business workflow evaluation with real-world pilot users

## Author

**Kumaraswamy Darugula**

AI/ML Engineer | Generative AI | Agentic AI | LLMOps

DBA specialization in Artificial Intelligence

- LinkedIn: https://www.linkedin.com/in/swamyd0723/
- GitHub: https://github.com/swamydarugula
