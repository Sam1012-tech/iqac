"""
validation.py - Reconcile extracted course rows against each sheet's own summary block.

For every (source file, student) the summary block states credits acquired (CA),
credits registered (CR), previous cumulative points (TGP PRV) and cumulative
points (CUML PNTS). The course rows extracted for the same student and file must
reproduce them exactly:

  V1 points     : sum(GP of course rows)            == CUML PNTS - TGP PRV
  V2 acquired   : sum(credits of rows with outcome 'pass') == CA
  V3 registered : sum(credits of all course rows)   == CR

These identities were confirmed empirically to hold for >98% of student-terms in
cleanly converted sheets, so a failure indicates an extraction or source problem,
not normal variation. A student-term is VALIDATED only if V1, V2 and V3 all hold;
otherwise every course row of that student-term is quarantined with the reasons.

Informational checks (reported, not used as gates):
  I1 summary internal : CUML CRDTS == TCRE PREV + CA
  I2 sgpa formula     : SGPA ~= term points / CR
  I3 cgpa formula     : CGPA ~= CUML PNTS / CUML CRDTS
I2 and I3 do not hold for a substantial share of rows (the institution's
SGPA/CGPA rules evidently differ from these simple formulas), so they are only
reported.
"""

from typing import Dict, List

import numpy as np
import pandas as pd

from src.ml.config import CGPA_TOLERANCE, SGPA_TOLERANCE

STRICT_CHECKS = ["v1_points", "v2_acquired", "v3_registered"]


def reconcile(course_df: pd.DataFrame, summary_df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per (sha256, usn) found in either table, with check results,
    `validation_status` and `quarantine_reasons`."""
    c = course_df.copy()
    c["credits_pass"] = np.where(c["outcome"] == "pass", c["credits"], 0.0)
    c["credits_missing"] = c["credits"].isna()
    c["gp_missing_numeric"] = c["gp_numeric"].isna() & c["gp_raw"].notna()
    agg = c.groupby(["sha256", "usn"]).agg(
        n_course_rows=("course_code_raw", "size"),
        sum_gp=("gp_numeric", lambda s: s.fillna(0).sum()),
        sum_credits=("credits", lambda s: s.fillna(0).sum()),
        sum_credits_pass=("credits_pass", "sum"),
        any_credits_missing=("credits_missing", "any"),
        any_gp_unparseable=("gp_missing_numeric", "any"),
        n_unknown_grades=("outcome", lambda s: int((s == "unknown").sum())),
    ).reset_index()

    s = summary_df.copy()
    keep = ["sha256", "usn", "summary_status", "credits_acquired", "credits_registered", "sgpa",
            "tgp_prev", "tcre_prev", "cuml_points", "cuml_credits", "cgpa", "cuml_reg_credits",
            "summary_duplicate_conflict"]
    s = s[[k for k in keep if k in s.columns]]
    m = s.merge(agg, on=["sha256", "usn"], how="outer", indicator=True)

    term_points = m["cuml_points"] - m["tgp_prev"]
    ok_summary = m["summary_status"].eq("ok")
    has_courses = m["n_course_rows"].fillna(0) > 0
    m["v1_points"] = ok_summary & has_courses & ((m["sum_gp"] - term_points).abs() < 0.5)
    m["v2_acquired"] = ok_summary & has_courses & ((m["sum_credits_pass"] - m["credits_acquired"]).abs() < 0.01)
    m["v3_registered"] = ok_summary & has_courses & ((m["sum_credits"] - m["credits_registered"]).abs() < 0.01)
    m["i1_cumulative_credits"] = ok_summary & ((m["tcre_prev"] + m["credits_acquired"] - m["cuml_credits"]).abs() < 0.01)
    with np.errstate(divide="ignore", invalid="ignore"):
        m["i2_sgpa_formula"] = ok_summary & ((term_points / m["credits_registered"] - m["sgpa"]).abs() <= SGPA_TOLERANCE)
        m["i3_cgpa_formula"] = ok_summary & ((m["cuml_points"] / m["cuml_credits"] - m["cgpa"]).abs() <= CGPA_TOLERANCE)

    reasons: List[str] = []
    for _, r in m.iterrows():
        rs = []
        if r["_merge"] == "right_only":
            rs.append("no_summary_row")
        elif r["summary_status"] != "ok":
            rs.append(f"summary_{r['summary_status']}")
        if r.get("summary_duplicate_conflict") is True:
            rs.append("conflicting_summary_rows")
        if r["_merge"] == "left_only" or not (r["n_course_rows"] > 0):
            rs.append("no_course_rows")
        elif r["summary_status"] == "ok":
            if r["any_credits_missing"]:
                rs.append("course_credits_missing")
            if not r["v1_points"]:
                rs.append("points_mismatch")
            if not r["v2_acquired"]:
                rs.append("acquired_credits_mismatch")
            if not r["v3_registered"]:
                rs.append("registered_credits_mismatch")
        reasons.append(";".join(rs))
    m["quarantine_reasons"] = reasons
    m["validation_status"] = np.where(m["quarantine_reasons"] == "", "validated", "quarantined")
    # Students who appear only in the summary block (no course rows) are not
    # course-level evidence; mark them separately rather than as failures.
    only_summary = m["quarantine_reasons"].eq("no_course_rows")
    m.loc[only_summary, "validation_status"] = "summary_only"
    m["term_points_from_summary"] = term_points
    return m.drop(columns=["_merge"])


def summarise_by_file(recon: pd.DataFrame, files: pd.DataFrame) -> pd.DataFrame:
    g = recon.groupby("sha256")
    out = pd.DataFrame({
        "student_terms": g.size(),
        "validated": g.apply(lambda d: int((d.validation_status == "validated").sum()), include_groups=False),
        "quarantined": g.apply(lambda d: int((d.validation_status == "quarantined").sum()), include_groups=False),
        "summary_only": g.apply(lambda d: int((d.validation_status == "summary_only").sum()), include_groups=False),
        "v1_points_ok": g["v1_points"].sum(),
        "v2_acquired_ok": g["v2_acquired"].sum(),
        "v3_registered_ok": g["v3_registered"].sum(),
        "i1_cumulative_credits_ok": g["i1_cumulative_credits"].sum(),
        "i2_sgpa_formula_ok": g["i2_sgpa_formula"].sum(),
        "i3_cgpa_formula_ok": g["i3_cgpa_formula"].sum(),
    }).reset_index()
    out["validated_pct"] = (100 * out["validated"] / (out["validated"] + out["quarantined"])).round(1)
    return files.merge(out, on="sha256", how="left")


def reason_counts(recon: pd.DataFrame) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for r in recon["quarantine_reasons"]:
        for x in filter(None, str(r).split(";")):
            counts[x] = counts.get(x, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))
