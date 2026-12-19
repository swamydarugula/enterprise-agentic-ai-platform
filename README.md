# enterprise-agentic-ai-platform
“Enterprise AI operations platform powered by LangGraph, multi-agent orchestration, Agentic RAG, MCP, and LLMOps.”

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
    TEL --> UI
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

## Engineering Validation

### Cross-Platform Regression Testing

| Metric | Windows | Linux Docker CI |
|---|---:|---:|
| Tests passed | 356 | 356 |
| Tests failed | 0 | 0 |
| Pass rate | 100% | 100% |
| Execution time | 124.35s | 24.49s |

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

Successful CI execution: 3 minutes 47 seconds.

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
| Cost tracking coverage | 100% |

These metrics represent two demonstration executions, not a production
performance benchmark or official API billing statement.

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

Payment execution is deliberately disabled.

Security evaluations use synthetic test scenarios and do not constitute
a comprehensive independent penetration test or compliance certification.

## Getting Started

### Prerequisites

- Docker Desktop or Docker Engine
- Docker Compose
- Git
- OpenAI API key for live AI demonstrations

### Clone the Repository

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

- Streamlit dashboard: http://localhost:8501
- FastAPI documentation: http://localhost:8000/docs
- Backend health: http://localhost:8000/health

Retrieve the temporary demonstration credentials from the backend
startup logs. These credentials are intended for local demonstrations.

### Stop the Application

```bash
docker compose stop
```

Persistent Docker volumes retain operational data across restarts.

## Project Structure

```text
enterprise-agentic-ai-platform/
├── .github/workflows/
│   └── ci.yml
├── src/
│   ├── api_observed.py
│   ├── enterprise_mcp_supervisor.py
│   ├── mcp_agent.py
│   ├── mcp_server.py
│   ├── rag_engine.py
│   ├── resilient_supervisor.py
│   ├── human_review_workflow.py
│   ├── secure_enterprise_supervisor_v22.py
│   ├── llmops_monitor.py
│   └── streamlit_app.py
├── tests/
├── data/
│   └── sample_invoice.pdf
├── docs/
│   └── invoice_policy.txt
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
- Distributed observability
- Expanded adversarial security evaluation
- Comprehensive model-level usage accounting
- Cloud deployment and infrastructure as code
- Load testing and scalability benchmarking

## Author

**Kumaraswamy Darugula**

AI/ML Engineer | Generative AI | Agentic AI | LLMOps

DBA specialization in Artificial Intelligence

LinkedIn: https://www.linkedin.com/in/swamyd0723/

GitHub: https://github.com/swamydarugula
