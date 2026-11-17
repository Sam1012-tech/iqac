"""
features.py - Leakage-safe feature tables for gateway-course failure prediction.

Prediction setting
------------------
Predict, at the start of Semester III, whether a regular-entry student will
receive an F on the FIRST attempt of a gateway course (CS31, CS32, CS34) in
their on-schedule Semester III term.

Information cut-off
-------------------
Only results published before the Sem III term may be used, i.e. the student's
on-schedule Sem I and Sem II terms. Every source row used for a feature carries
its term index, and `build_gateway_tables` asserts that all of them are strictly
earlier than the student's Sem III term. Repeat attempts of Sem I/II courses
happen in the Sem III term or later, so they are excluded by construction;
there is therefore no pre-Sem-III repeat-attempt feature.

Population
----------
Regular-entry students only. Lateral entrants join in Sem III and have no
in-house Sem I/II record, so a model of this kind cannot score them; they are
covered by the descriptive lateral-entry analysis (Phase 5).

Missing data
------------
No missing academic record is silently filled. A student is excluded (with the
reason recorded) when a required Sem I/II summary or the validated Sem II course
rows are missing. The only feature allowed to be missing is the Sem II maths
grade point (when maths was NE/AB/DX/not taken); it is imputed inside the
model pipeline with the training-fold median AND an explicit missing-indicator
column, so the model sees that it was missing.
(A 'lowest Sem II grade point' feature was considered and dropped: it is
undefined for students with no graded Sem II course - the highest-risk group -
so it would have forced their exclusion.)

Targets
-------
* label_F       : 1 = F, 0 = graded pass (O..P). NE/AB/DX/unknown/pending are
                  excluded from this target and reported separately.
* label_nonpass : sensitivity target, 1 = F/NE/AB (verified non-pass codes),
                  0 = graded pass; DX/unknown/pending excluded.
Student level: label_any_F = 1 if F in any observed gateway course; 0 if every
observed gateway course was a graded pass; otherwise excluded.
"""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

GATEWAY_COURSES = ["CS31", "CS32", "CS34"]
MATHS_SEM2 = ["MA21", "MAC21"]

FEATURE_SPEC: Dict[str, str] = {
    "sgpa_s1": "SGPA of on-schedule Sem I (sheet summary block)",
    "sgpa_s2": "SGPA of on-schedule Sem II (sheet summary block)",
    "cgpa_s2": "CGPA at end of Sem II (sheet summary block)",
    "uncleared_credits_s1": "Credits registered minus credits acquired in Sem I (backlog credits)",
    "uncleared_credits_s2": "Credits registered minus credits acquired in Sem II (backlog credits)",
    "n_F_s2": "Number of Sem II courses graded F (validated course rows)",
    "n_NE_AB_s2": "Number of Sem II courses marked NE or AB",
    "maths_gp_s2": "Grade point in Sem II mathematics (MA21/MAC21); missing if not graded",
}
FEATURES: List[str] = list(FEATURE_SPEC)
REQUIRED_FEATURES: List[str] = [f for f in FEATURES if f != "maths_gp_s2"]


def _term_index(ay_start: pd.Series, semester: pd.Series) -> pd.Series:
    return ay_start * 2 + (semester % 2 == 0).astype(int)


def build_gateway_tables(course_records: pd.DataFrame, student_terms: pd.DataFrame
                         ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return (student_table, course_table).

    student_table: one row per regular student of every batch with Sem I/II data,
                   features, cut-off audit columns, student-level labels (NaN when
                   not yet observable, e.g. the newest batch) and exclusion reason.
    course_table : one row per (student, gateway course) first attempt, with
                   course-level labels.
    """
    cr = course_records.copy()
    st = student_terms.copy()
    cr["batch_cohort"] = cr["batch_cohort"].astype(str).str.zfill(2)
    st["batch_cohort"] = st["batch_cohort"].astype(str).str.zfill(2)

    # ---- Sem I/II summary rows (on schedule, regular, summary block parsed)
    s = st[(st["entry_type"] == "Regular") & st["semester"].isin([1, 2])
           & (st["registration_timing"] == "on_schedule") & (st["summary_status"] == "ok")].copy()
    s["term_index"] = _term_index(s["ay_start"], s["semester"])
    dup = s.duplicated(["usn", "semester"], keep=False)
    if dup.any():
        raise ValueError(f"multiple on-schedule summary rows for {int(dup.sum())} student-semesters")
    wide = s.pivot(index="usn", columns="semester",
                   values=["sgpa", "cgpa", "credits_registered", "credits_acquired", "term_index"])
    wide.columns = [f"{a}_s{b}" for a, b in wide.columns]
    expected = [f"{a}_s{b}" for a in ("sgpa", "cgpa", "credits_registered", "credits_acquired", "term_index")
                for b in (1, 2)]
    wide = wide.reindex(columns=expected)   # a semester absent for everyone stays NaN (-> exclusion)
    base = s.drop_duplicates("usn").set_index("usn")[["batch_cohort", "entry_type"]]
    stu = base.join(wide)
    stu["uncleared_credits_s1"] = stu["credits_registered_s1"] - stu["credits_acquired_s1"]
    stu["uncleared_credits_s2"] = stu["credits_registered_s2"] - stu["credits_acquired_s2"]

    # cut-off: the on-schedule Sem III term of the student's batch
    batch_year = 2000 + stu["batch_cohort"].astype(int)
    stu["cutoff_term_index"] = (batch_year + 1) * 2

    # ---- Sem II course-level features (validated rows of the on-schedule Sem II term)
    c2 = cr[(cr["semester"] == 2) & (cr["registration_timing"] == "on_schedule") & (cr["entry_type"] == "Regular")]
    g = c2.groupby("usn")
    feats2 = pd.DataFrame({
        "n_F_s2": g["grade_raw"].apply(lambda x: int((x == "F").sum())),
        "n_NE_AB_s2": g["grade_raw"].apply(lambda x: int(x.isin(["NE", "AB"]).sum())),
        "s2_course_term_index": g["term_index"].max(),
    })
    m = c2[c2["base_code"].isin(MATHS_SEM2)]
    feats2["maths_gp_s2"] = m.groupby("usn")["grade_point_scale"].max()
    stu = stu.join(feats2)

    # ---- leakage audit: every source term must precede the cut-off
    src_terms = stu[["term_index_s1", "term_index_s2", "s2_course_term_index"]]
    stu["max_source_term_index"] = src_terms.max(axis=1)
    leak = stu["max_source_term_index"] >= stu["cutoff_term_index"]
    if leak.any():
        raise AssertionError(f"leakage: {int(leak.sum())} students use data from or after Sem III")

    # ---- exclusions (explicit, never imputed)
    reasons = []
    for _, r in stu.iterrows():
        rs = [f"missing_{f}" for f in REQUIRED_FEATURES if pd.isna(r.get(f))]
        reasons.append(";".join(rs))
    stu["feature_exclusion"] = reasons

    # ---- targets
    t = cr[cr["base_code"].isin(GATEWAY_COURSES) & (cr["semester"] == 3)
           & (cr["registration_timing"] == "on_schedule") & (cr["observed_attempt_no"] == 1)
           & (cr["entry_type"] == "Regular")].copy()
    t["label_F"] = np.select([t["grade_raw"] == "F", t["grade_class"] == "graded_pass"], [1.0, 0.0], np.nan)
    t["label_nonpass"] = np.select(
        [t["outcome"].isin(["fail", "not_eligible", "absent"]), t["grade_class"] == "graded_pass"], [1.0, 0.0], np.nan)
    t["label_status"] = np.where(t["label_F"].notna(), "labelled", "excluded_" + t["grade_raw"].astype(str))
    assert (t["term_index"] >= (2000 + t["batch_cohort"].astype(int) + 1) * 2).all()

    def _student_label(col: str) -> pd.Series:
        def f(x):
            if (x == 1).any():
                return 1.0
            if x.notna().all() and len(x):
                return 0.0
            return np.nan
        return t.groupby("usn")[col].apply(f)

    stu["label_any_F"] = _student_label("label_F")
    stu["label_any_nonpass"] = _student_label("label_nonpass")
    stu["n_gateway_observed"] = t.groupby("usn").size()
    stu["n_gateway_observed"] = stu["n_gateway_observed"].fillna(0).astype(int)
    stu["has_sem3_outcome"] = stu["n_gateway_observed"] > 0

    course_tbl = t[["usn", "batch_cohort", "base_code", "course_code_raw", "course_title", "grade_raw",
                    "label_F", "label_nonpass", "label_status", "term_index", "record_id"]].merge(
        stu[FEATURES + ["feature_exclusion", "cutoff_term_index", "max_source_term_index"]],
        left_on="usn", right_index=True, how="left")
    course_tbl["feature_exclusion"] = course_tbl["feature_exclusion"].fillna("no_sem1_sem2_summary")

    keep = (["batch_cohort", "entry_type"] + FEATURES
            + ["feature_exclusion", "cutoff_term_index", "max_source_term_index",
               "label_any_F", "label_any_nonpass", "n_gateway_observed", "has_sem3_outcome"])
    return stu[keep].reset_index().rename(columns={"index": "usn"}), course_tbl.reset_index(drop=True)
