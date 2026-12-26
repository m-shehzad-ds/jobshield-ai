"""Private-input dependent verification of the original seven-route V2 app."""
from __future__ import annotations
import json
from pathlib import Path
import sys
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jobshield_engine import parse_bulk_input, mapped_fields, inspect_many, load_baseline  # noqa: E402


def main():
    app = AppTest.from_file(ROOT / "app.py", default_timeout=90).run()
    pages = ("Home", "Job Screening", "Bulk Analysis", "Analytics Dashboard",
             "Model Insights", "Prediction History", "About Project")
    passed = []
    for page in pages:
        app.sidebar.radio(key="jobshield_page").set_value(page).run()
        assert not app.exception, (page, app.exception)
        passed.append(page)
    app.sidebar.radio(key="jobshield_page").set_value("Job Screening").run()
    app.radio(key="js_screen_mode").set_value("Built-in demonstration").run()
    app.button(key="js_analyze_ad").click().run()
    assert not app.exception and len(app.session_state["_js_private_history"]) >= 1
    rows = parse_bulk_input(
        b'description\n"Registration fee and send bank details"\n"Analytics interview and support team"\n',
        "fictional.csv",
    )
    values = mapped_fields(rows, {"description": "description"})
    assert len(values) == 2 and len(inspect_many(load_baseline(ROOT / "model/model.joblib"), values)) == 2
    print(json.dumps({"seven_routes": passed, "screening_session_history_checked": True,
                      "fictional_csv_parse_and_model_inference": True}, indent=2))


if __name__ == "__main__":
    main()
