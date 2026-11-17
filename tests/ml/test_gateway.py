"""Leakage, validation-design and metric tests for the gateway predictor."""

import os

import numpy as np
import pandas as pd
import pytest

from src.ml.config import ML_DATA_DIR
from src.ml.evaluation import binary_metrics, forward_chaining, leave_one_cohort_out
from src.ml.features import FEATURES, REQUIRED_FEATURES, build_gateway_tables

HAS_DATASET = os.path.exists(os.path.join(ML_DATA_DIR, "course_records.csv"))


# ---------------------------------------------------------------- unit

def test_forward_chaining_never_trains_on_future_or_test_cohort():
    for train, test in forward_chaining(["23", "21", "24", "22"]):
        assert all(t < test for t in train)
        assert test not in train


def test_loco_holds_out_whole_cohort():
    folds = list(leave_one_cohort_out(["21", "22", "23"]))
    assert len(folds) == 3
    for train, test in folds:
        assert test not in train and len(train) == 2


def test_metrics_on_perfect_and_constant_scores():
    y = np.array([0, 0, 0, 1, 1])
    m = binary_metrics(y, np.array([0.1, 0.2, 0.3, 0.8, 0.9]))
    assert m["roc_auc"] == 1.0 and m["pr_auc"] == 1.0 and m["recall_top20"] == 0.5
    c = binary_metrics(y, np.full(5, 0.4))
    assert c["roc_auc"] == 0.5
    assert "accuracy" not in m   # deliberately not reported


def _synthetic():
    cr = pd.DataFrame([
        # Sem II (2021-22 even term) course rows for batch 21
        dict(usn="U1", batch_cohort="21", entry_type="Regular", semester=2, registration_timing="on_schedule",
             grade_raw="A", grade_class="graded_pass", outcome="pass", grade_point_scale=8, base_code="MA21",
             term_index=2021 * 2 + 1, observed_attempt_no=1, course_code_raw="MA21", course_title="M",
             record_id="a"),
        # Sem III gateway first attempt (2022-23 odd term)
        dict(usn="U1", batch_cohort="21", entry_type="Regular", semester=3, registration_timing="on_schedule",
             grade_raw="F", grade_class="graded_fail", outcome="fail", grade_point_scale=0, base_code="CS32",
             term_index=2022 * 2, observed_attempt_no=1, course_code_raw="CS32", course_title="D",
             record_id="b"),
        # a LATER repeat of a Sem I course - must not enter features
        dict(usn="U1", batch_cohort="21", entry_type="Regular", semester=1, registration_timing="later_than_schedule",
             grade_raw="F", grade_class="graded_fail", outcome="fail", grade_point_scale=0, base_code="MA11",
             term_index=2022 * 2, observed_attempt_no=2, course_code_raw="MA11", course_title="M",
             record_id="c"),
    ])
    st = pd.DataFrame([
        dict(usn="U1", batch_cohort="21", entry_type="Regular", semester=1, ay_start=2021,
             registration_timing="on_schedule", summary_status="ok", sgpa=7.0, cgpa=7.0,
             credits_registered=20, credits_acquired=17),
        dict(usn="U1", batch_cohort="21", entry_type="Regular", semester=2, ay_start=2021,
             registration_timing="on_schedule", summary_status="ok", sgpa=8.0, cgpa=7.5,
             credits_registered=20, credits_acquired=20),
    ])
    return cr, st


def test_features_use_only_pre_sem3_terms():
    cr, st = _synthetic()
    stu, course = build_gateway_tables(cr, st)
    r = stu.set_index("usn").loc["U1"]
    assert r["max_source_term_index"] < r["cutoff_term_index"]
    assert r["n_F_s2"] == 0            # the later Sem I repeat F is not counted
    assert r["uncleared_credits_s1"] == 3
    assert r["label_any_F"] == 1
    assert course.loc[0, "label_F"] == 1


def test_missing_required_record_excludes_instead_of_imputing():
    cr, st = _synthetic()
    st = st[st["semester"] == 1]                 # Sem II summary missing
    stu, _ = build_gateway_tables(cr, st)
    r = stu.set_index("usn").loc["U1"]
    assert "missing_sgpa_s2" in r["feature_exclusion"]
    assert pd.isna(r["sgpa_s2"])


def test_unverified_codes_are_not_labels():
    cr, st = _synthetic()
    cr.loc[1, ["grade_raw", "grade_class", "outcome"]] = ["DX", "unknown", "unknown"]
    stu, course = build_gateway_tables(cr, st)
    assert pd.isna(course.loc[0, "label_F"]) and pd.isna(course.loc[0, "label_nonpass"])
    assert pd.isna(stu.set_index("usn").loc["U1", "label_any_F"])


# ---------------------------------------------------------------- on the real validated dataset

@pytest.mark.skipif(not HAS_DATASET, reason="validated dataset not built")
def test_real_tables_pass_leakage_audit():
    cr = pd.read_csv(os.path.join(ML_DATA_DIR, "course_records.csv"), low_memory=False)
    st = pd.read_csv(os.path.join(ML_DATA_DIR, "student_terms.csv"))
    stu, course = build_gateway_tables(cr, st)
    assert (stu["max_source_term_index"].dropna() < stu["cutoff_term_index"][stu["max_source_term_index"].notna()]).all()
    assert (stu["entry_type"] == "Regular").all()
    ok = stu[stu["feature_exclusion"] == ""]
    assert ok[REQUIRED_FEATURES].notna().all().all()
    assert set(FEATURES) - set(REQUIRED_FEATURES) == {"maths_gp_s2"}
