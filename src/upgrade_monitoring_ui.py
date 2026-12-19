from pathlib import Path


ROOT = Path(__file__).resolve().parent

TARGET = ROOT / "streamlit_app.py"

BACKUP = ROOT / "streamlit_app.py.bak"


def main():

    original = TARGET.read_text(
        encoding="utf-8"
    )

    start_marker = 'elif page == "Monitoring":'

    end_marker = 'elif page == "Security":'

    replacement = '''elif page == "Monitoring":

    from monitoring_dashboard import (
        render_monitoring_dashboard
    )

    render_monitoring_dashboard(
        api_request,
        role
    )


'''

    if replacement in original:

        print("Monitoring dashboard already upgraded.")

        return

    if (
        original.count(start_marker) != 1
        or original.count(end_marker) != 1
    ):

        raise RuntimeError(
            "Expected monitoring section not found."
        )

    start = original.index(start_marker)

    end = original.index(end_marker, start)

    updated = (
        original[:start]
        + replacement
        + original[end:]
    )

    compile(
        updated,
        str(TARGET),
        "exec"
    )

    if not BACKUP.exists():

        BACKUP.write_text(
            original,
            encoding="utf-8"
        )

    TARGET.write_text(
        updated,
        encoding="utf-8"
    )

    print("=" * 60)
    print("PERSISTENT MONITORING UI UPGRADE")
    print("=" * 60)

    print("Original application backed up: True")
    print("Monitoring dashboard integrated: True")
    print("Existing application pages preserved: True")
    print("Syntax verification: PASSED")
    print("Upgrade status: SUCCESSFUL")


if __name__ == "__main__":

    main()