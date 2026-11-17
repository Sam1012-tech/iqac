"""Headless render test of the ML Insights dashboard section (Streamlit AppTest)."""

import os

import pytest

from src.ml.config import ML_DATA_DIR, PROJECT_ROOT

HAS_OUTPUTS = os.path.exists(os.path.join(ML_DATA_DIR, "dataset_manifest.json"))

SCRIPT = f"""
import sys
sys.path.insert(0, {PROJECT_ROOT!r})
from dashboard.ml_insights import render
render({PROJECT_ROOT!r})
"""


@pytest.mark.skipif(not HAS_OUTPUTS, reason="ML outputs not generated")
def test_ml_insights_renders_all_sections_without_errors():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_string(SCRIPT, default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    text = " ".join(m.value for m in at.markdown)
    for heading in ("Gateway courses", "final CGPA", "lateral-entry", "grade trends", "Model evaluation",
                    "Dataset quality"):
        assert heading.lower() in text.lower(), heading


@pytest.mark.skipif(not HAS_OUTPUTS, reason="ML outputs not generated")
def test_full_dashboard_nba_and_ml_tabs_render():
    """End-to-end: the whole app (official NBA tabs + ML tab) runs without errors and
    the official NBA headline figures are still produced."""
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(os.path.join(PROJECT_ROOT, "dashboard", "app.py"), default_timeout=300).run()
    assert not at.exception, [e.value for e in at.exception]
    labels = {m.label: m.value for m in at.metric}
    assert "Total Score (4.1-4.5)" in labels
    assert "ML Insights" in [s.value for s in at.subheader]


@pytest.mark.skipif(not HAS_OUTPUTS, reason="ML outputs not generated")
def test_no_student_level_identifiers_displayed():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_string(SCRIPT, default_timeout=60).run()
    for df in at.dataframe:
        assert "usn" not in [str(c).lower() for c in df.value.columns]
