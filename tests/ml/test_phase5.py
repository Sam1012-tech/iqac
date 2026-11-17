"""Tests for Phase 5: statistics helpers, CGPA checkpoint features, course equivalence."""

import numpy as np
import pandas as pd

from src.ml.cgpa_predictor import FEATS, checkpoint_features, student_wide
from src.ml.grade_drift import assign_groups, norm_title
from src.ml.stats_utils import chi2_cramers_v, cliffs_delta, fisher_2x2, holm, wilson_ci


def test_holm_is_monotone_and_bounded():
    adj = holm([0.01, 0.04, 0.03, np.nan])
    assert adj[0] == 0.03 and abs(adj[2] - 0.06) < 1e-12 and adj[1] == 0.06
    assert np.isnan(adj[3])
    assert max(a for a in adj if not np.isnan(a)) <= 1


def test_effect_sizes():
    assert cliffs_delta([5, 6, 7], [1, 2, 3]) == 1.0
    assert cliffs_delta([1, 2], [1, 2]) == 0.0
    _, p = fisher_2x2(10, 20, 10, 20)
    assert p == 1.0
    lo, hi = wilson_ci(0, 52)
    assert lo == 0 and 0 < hi < 0.1
    _, _, v = chi2_cramers_v(np.array([[50, 0], [0, 50]]))
    assert abs(v - 1) < 1e-9


def _terms(sems, usn="U1", batch="21"):
    return pd.DataFrame([dict(usn=usn, batch_cohort=batch, entry_type="Regular", registration_timing="on_schedule",
                              summary_status="ok", semester=k, sgpa=7 + k * 0.1, cgpa=7 + k * 0.05,
                              credits_registered=20, credits_acquired=20 - (k == 1)) for k in sems])


def test_checkpoint_features_ignore_later_semesters():
    w = student_wide(_terms(range(1, 9)))
    f2 = checkpoint_features(w, 2)
    w_mut = w.copy()
    for k in range(3, 9):                       # changing the future must not change the features
        w_mut[f"sgpa_s{k}"] = 0.0
        w_mut[f"cgpa_s{k}"] = 0.0
        w_mut[f"uncleared_s{k}"] = 99
    pd.testing.assert_frame_equal(f2, checkpoint_features(w_mut, 2))
    assert f2.loc["U1", "uncleared_cum"] == 1
    assert set(FEATS) == set(f2.columns)


def test_missing_semester_gives_nan_not_default():
    w = student_wide(_terms([1, 3, 4]))          # Sem II missing
    f = checkpoint_features(w, 4)
    assert np.isnan(f.loc["U1", "uncleared_cum"])


def test_title_normalisation_and_versions():
    assert norm_title("Data Communicatio n & Networking") == norm_title("Data Communication and Networking")
    d = pd.DataFrame({"base_code": ["CS44"] * 4,
                      "course_title": ["Data Communicatio n and Networking", "Data Communicatio n & Networking",
                                       "Operating Systems", "Data Communicatio n and Networking"]})
    g = assign_groups(d)
    assert g["course_group"].nunique() == 2
    assert g.loc[0, "course_group"] == g.loc[1, "course_group"] != g.loc[2, "course_group"]
