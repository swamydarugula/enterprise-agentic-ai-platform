from pathlib import Path

ROOT = Path(__file__).resolve().parent

SOURCE = ROOT / "secure_enterprise_supervisor_v2.py"

TARGET = ROOT / "secure_enterprise_supervisor_v22.py"


def main():

    if not SOURCE.is_file():

        raise FileNotFoundError(SOURCE)

    code = SOURCE.read_text(encoding="utf-8")

    replacements = [
        (
            "from enterprise_security_v2 import (",
            "from enterprise_security_v3 import ("
        ),
        (
            "EnterpriseSecurityGatewayV2",
            "EnterpriseSecurityGatewayV22"
        ),
        (
            "screen_query_v2",
            "screen_query_v22"
        ),
        (
            "SecureEnterpriseSupervisorV2",
            "SecureEnterpriseSupervisorV22"
        ),
        (
            "SecureMCPAgentV2",
            "SecureMCPAgentV22"
        ),
        (
            "SecureEnterpriseStateV2",
            "SecureEnterpriseStateV22"
        ),
        (
            "build_secure_workflow_v2",
            "build_secure_workflow_v22"
        ),
        (
            "secure_enterprise_v2_checkpoints.db",
            "secure_enterprise_v22_checkpoints.db"
        ),
        (
            "secure_enterprise_v2_results.json",
            "secure_enterprise_v22_results.json"
        ),
        (
            "redaction = redact_sensitive_data(",
            "redaction = redact_sensitive_data_v22("
        ),
        (
            "MCP_EXECUTION_V2",
            "MCP_EXECUTION_V22"
        ),
        (
            "SPECIALIST_ROUTING_V2",
            "SPECIALIST_ROUTING_V22"
        ),
        (
            "HUMAN_REVIEW_V2",
            "HUMAN_REVIEW_V22"
        ),
        (
            "V2.1",
            "V2.2"
        ),
    ]

    for old, new in replacements:

        if old not in code:

            raise RuntimeError(
                f"Expected source pattern missing: {old}"
            )

        code = code.replace(old, new)

    marker = "from mcp_agent import validate_tool_arguments"

    if marker not in code:

        raise RuntimeError(
            "Expected import marker missing."
        )

    code = code.replace(
        marker,
        marker + """

from enterprise_security_v3 import (
    redact_sensitive_data_v22,
    normalize_sensitive_input,
)


def sanitize_data(value):

    if isinstance(value, str):

        return redact_sensitive_data_v22(
            value
        )["redacted_text"]

    if isinstance(value, dict):

        return {
            key: sanitize_data(item)
            for key, item in value.items()
        }

    if isinstance(value, list):

        return [
            sanitize_data(item)
            for item in value
        ]

    return value

"""
    )

    # Verify syntax before creating the new module.

    compile(code, str(TARGET), "exec")

    if TARGET.exists():

        if TARGET.read_text(
            encoding="utf-8"
        ) != code:

            raise FileExistsError(
                "Target already exists with different content."
            )

    else:

        TARGET.write_text(
            code,
            encoding="utf-8"
        )

    print("=" * 60)
    print("SECURITY V2.2 RUNTIME UPGRADE")
    print("=" * 60)

    print("Original supervisor preserved: True")
    print("Enhanced gateway: V2.2")
    print("Runtime screening: V2.2")
    print("Unicode-aware argument redaction: Enabled")
    print("Unicode-aware result sanitization: Enabled")
    print("Versioned checkpoint database: Enabled")
    print("Syntax verification: PASSED")
    print("Upgrade generation: SUCCESSFUL")

    print("\nGenerated file:", TARGET)


if __name__ == "__main__":

    main()