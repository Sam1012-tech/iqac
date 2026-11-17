"""
Integration tests on the real result sheets (skipped if they are not present).
They assert invariants of the validated dataset rather than exact counts, so that
adding new result sheets does not break them.
"""

import glob
import os
import re

import pandas as pd
import pytest

from src.ml.config import PROJECT_ROOT

HAS_DATA = bool(glob.glob(os.path.join(PROJECT_ROOT, "RESULT_SHEETS_*", "*.xlsx")))
pytestmark = pytest.mark.skipif(not HAS_DATA, reason="result sheets not available")


@pytest.fixture(scope="module")
def built():
    from src.ml.dataset_builder import build
    return build(write=False, run_nba_crosscheck=False)


def test_duplicate_files_excluded(built):
    inv = built["inventory"]
    canon = inv[inv["is_canonical"]]
    assert canon["sha256"].is_unique
    assert len(canon) == built["stats"]["files_unique"]
    # every non-canonical file has a canonical twin with the same hash
    assert set(inv.loc[~inv["is_canonical"], "sha256"]) <= set(canon["sha256"])


def test_one_record_per_student_course_term(built):
    c = built["course_records"]
    assert c["record_id"].is_unique
    key = c["course_code_raw"].fillna("<missing>")
    assert not c.assign(k=key).duplicated(["sha256", "usn", "k"]).any()


def test_validated_terms_satisfy_all_strict_checks(built):
    st = built["student_terms"]
    v = st[st["validation_status"] == "validated"]
    assert len(v) > 0
    assert v["v1_points"].all() and v["v2_acquired"].all() and v["v3_registered"].all()
    assert (v["summary_status"] == "ok").all()


def test_course_records_only_from_validated_terms(built):
    c = built["course_records"]
    st = built["student_terms"]
    ok = set(map(tuple, st.loc[st["validation_status"] == "validated", ["sha256", "usn"]].values))
    assert set(map(tuple, c[["sha256", "usn"]].values)) <= ok


def test_unknown_codes_never_become_pass_or_fail(built):
    c = pd.concat([built["course_records"], built["quarantined_course_records"]])
    for code in ["DX", "PP", "X", "I", "S", "W"]:
        assert set(c.loc[c["grade_raw"] == code, "outcome"]) <= {"unknown"}


def test_no_names_in_usn_fields(built):
    for name in ("course_records", "quarantined_course_records", "student_terms"):
        usn_raw = built[name]["usn_raw"].astype(str)
        assert usn_raw.str.fullmatch(r"1MS\d{2}[A-Z]{2}\d{3}(-[TD])?").all(), name


def test_redacted_anomaly_details(built):
    a = built["anomalies"]
    assert not a["detail"].str.contains(r"1MS\d{2}[A-Z]{2}\d{3}-T[A-Z]", regex=True).any()


def test_pdf_sources_pass_strict_validation(built):
    bf = built["by_file"]
    pdf = bf[bf["mode"] == "pdf"]
    assert len(pdf) >= 1
    assert (pdf["validated"] / (pdf["validated"] + pdf["quarantined"]) > 0.95).all()


def test_tal_is_not_numeric(built):
    st = built["student_terms"]
    tal = st[st["summary_status"] == "pending_TAL"]
    assert tal[["credits_acquired", "sgpa", "cgpa"]].isna().all().all()
