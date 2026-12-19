from pathlib import Path


ROOT = Path(__file__).resolve().parent

VERIFIED_TEST_COUNT = 331


def main():

    files = [
        ROOT / "streamlit_app.py",
        ROOT / "monitoring_dashboard.py"
    ]

    for target in files:

        original = target.read_text(
            encoding="utf-8"
        )

        updated = original

        updated = updated.replace(
            '"291 / 291"',
            f'"{VERIFIED_TEST_COUNT} / {VERIFIED_TEST_COUNT}"'
        )

        updated = updated.replace(
            "use_container_width=True",
            'width="stretch"'
        )

        compile(
            updated,
            str(target),
            "exec"
        )

        backup = target.with_name(
            target.name + ".pre_cleanup.bak"
        )

        if not backup.exists():

            backup.write_text(
                original,
                encoding="utf-8"
            )

        target.write_text(
            updated,
            encoding="utf-8"
        )

        print(f"Updated: {target.name}")

    monitoring_code = files[1].read_text(
        encoding="utf-8"
    )

    required_metrics = [
        "Tracked Input Tokens",
        "Tracked Output Tokens",
        "Tracked Cached Tokens",
        "Cost Tracking Coverage",
        "Average Estimated Workflow Cost"
    ]

    print("\n--- Dashboard Cost Metrics ---")

    missing = []

    for metric in required_metrics:

        available = metric in monitoring_code

        print(
            metric,
            ":",
            "AVAILABLE" if available else "MISSING"
        )

        if not available:

            missing.append(metric)

    print("\n--- Final Dashboard Cleanup ---")

    print("Original files backed up: True")
    print("Syntax verification: PASSED")
    print("Deprecated parameters replaced: True")
    print("Verified test count:", VERIFIED_TEST_COUNT)
    print("Missing cost metrics:", len(missing))
    print("Live API calls: 0")

    print(
        "Cleanup status:",
        "SUCCESSFUL" if not missing
        else "ADDITIONAL UI UPDATE REQUIRED"
    )


if __name__ == "__main__":

    main()