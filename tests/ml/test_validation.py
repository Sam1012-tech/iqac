"""Reconciliation tests on synthetic frames."""

import numpy as np
import pandas as pd

from src.ml.validation import reconcile


def _course(usn, credits, grade, gp, outcome):
    return {"sha256": "f", "usn": usn, "course_code_raw": f"C{credits}{grade}", "credits": credits,
            "gp_raw": None if gp is None else str(gp), "gp_numeric": np.nan if gp is None else float(gp),
            "outcome": outcome}


def _summary(usn, ca, cr, tgp_prev, cuml_points, status="ok"):
    return {"sha256": "f", "usn": usn, "summary_status": status, "credits_acquired": ca,
            "credits_registered": cr, "sgpa": 0.0, "tgp_prev": tgp_prev, "tcre_prev": 0.0,
            "cuml_points": cuml_points, "cuml_credits": ca, "cgpa": 0.0, "cuml_reg_credits": cr}


def test_consistent_student_term_validates():
    c = pd.DataFrame([_course("U1", 4, "A", 32, "pass"), _course("U1", 3, "F", 0, "fail")])
    s = pd.DataFrame([_summary("U1", ca=4, cr=7, tgp_prev=100, cuml_points=132)])
    r = reconcile(c, s).iloc[0]
    assert r["validation_status"] == "validated" and r["quarantine_reasons"] == ""


def test_points_mismatch_quarantines():
    c = pd.DataFrame([_course("U1", 4, "A", 32, "pass")])
    s = pd.DataFrame([_summary("U1", ca=4, cr=4, tgp_prev=0, cuml_points=36)])
    r = reconcile(c, s).iloc[0]
    assert r["validation_status"] == "quarantined" and "points_mismatch" in r["quarantine_reasons"]


def test_missing_course_row_fails_registered_credits():
    c = pd.DataFrame([_course("U1", 4, "A", 32, "pass")])
    s = pd.DataFrame([_summary("U1", ca=4, cr=7, tgp_prev=0, cuml_points=32)])
    r = reconcile(c, s).iloc[0]
    assert "registered_credits_mismatch" in r["quarantine_reasons"]


def test_unknown_code_is_not_counted_as_acquired():
    c = pd.DataFrame([_course("U1", 3, "DX", 0, "unknown")])
    s = pd.DataFrame([_summary("U1", ca=3, cr=3, tgp_prev=0, cuml_points=0)])
    r = reconcile(c, s).iloc[0]
    assert "acquired_credits_mismatch" in r["quarantine_reasons"]


def test_tal_summary_and_summary_only():
    c = pd.DataFrame([_course("U1", 4, "A", 32, "pass")])
    s = pd.DataFrame([_summary("U1", None, None, None, None, status="pending_TAL"),
                      _summary("U2", ca=20, cr=20, tgp_prev=0, cuml_points=160)])
    r = reconcile(c, s).set_index("usn")
    assert r.loc["U1", "validation_status"] == "quarantined"
    assert "summary_pending_TAL" in r.loc["U1", "quarantine_reasons"]
    assert r.loc["U2", "validation_status"] == "summary_only"
