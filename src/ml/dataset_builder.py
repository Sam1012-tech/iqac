"""
dataset_builder.py - Phase 2: build and validate the student-course-attempt dataset.

Pipeline
--------
1. Inventory every file under RESULT_SHEETS_*; SHA-256 hash; group duplicates.
2. Extract each unique file once (course_extractor.extract_file).
3. Choose the canonical copy of each duplicate group (folder cohort == dominant
   batch cohort of the students in the file).
4. Enrich rows: USN parsing, grade class/outcome, credits, grade points,
   course-code parsing, term (semester, academic year), schedule check.
5. Remove exact within-file duplicates; flag conflicting duplicates.
6. Reconcile course rows with the sheet summary block (validation.reconcile).
   Only student-terms passing all strict checks enter the validated dataset.
7. Number attempts per (student, base course code) across terms.
8. Cross-check summary rows against data/raw/21-25.xlsx and the official
   parser's Z counts (read-only; the NBA pipeline is not modified).
9. Write datasets to ml_data/ and reports to reports/ml/.

Privacy: student names are never written. Name text that a damaged Excel
conversion fused into USN cells or grade columns is redacted.

Run:  python -m src.ml.dataset_builder
"""

import json
import os
import re
import sys
from collections import Counter
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.ml import config
from src.ml.course_codes import parse_course_code
from src.ml.course_extractor import ExtractionResult, extract_file
from src.ml.grades import classify_grade, looks_like_grade, outcome_for_class, scale_grade_point
from src.ml.inventory import discover_files, group_duplicates
from src.ml.usn import parse_usn
from src.ml.validation import reason_counts, reconcile, summarise_by_file

_USN_WITH_NAME = re.compile(r"(1MS\d{2}[A-Z]{2}\d{3}-[TD])[A-Z][A-Z .']*")


# --------------------------------------------------------------------------- privacy helpers

def clean_usn_raw(raw: str) -> str:
    p = parse_usn(raw)
    if p is None:
        return raw
    return p["usn"] + (f"-{p['usn_suffix']}" if p["usn_suffix"] else "")


def redact_detail(kind: str, detail: str) -> str:
    d = _USN_WITH_NAME.sub(r"\1", str(detail))
    if kind in ("non_grade_token", "unmapped_token"):
        def _r(m):
            tok = m.group(1)
            try:
                float(tok)
                return f"'{tok}'"
            except ValueError:
                return f"'{tok}'" if looks_like_grade(tok) else "'<text redacted>'"
        d = re.sub(r"'([^']*)'", _r, d)
    return d


# --------------------------------------------------------------------------- course category

def course_category_heuristic(base: Optional[str]) -> Optional[str]:
    """Course category is NOT printed in the result sheets. This heuristic reads it
    from naming conventions and is labelled as such everywhere it is used."""
    if not base:
        return None
    b = base.upper()
    if "AEC" in b:
        return "ability_enhancement"
    if re.search(r"^[A-Z]{2,4}OE\d", b):
        return "open_elective"
    if re.match(r"^CSE\d", b):
        return "professional_elective"
    if "INT" in b or b.endswith("IN"):
        return "internship"
    if re.match(r"^(CSP|CSAP)\d", b) or re.match(r"^CS(P|IN)$", b):
        return "project"
    if re.match(r"^[A-Z]{2,4}L\d", b) or re.match(r"^[A-Z]{2,3}LC\d", b) or re.match(r"^[A-Z]{2}L\d", b):
        return "laboratory"
    if re.match(r"^(MA|MAT|MAC|AM)\d", b) or b.startswith("CSMAT"):
        return "mathematics"
    if re.match(r"^(HS|HSS|HSC|HSCC|HSCP|UHV|NS|PE|YO|AL)\d", b):
        return "humanities_or_mandatory"
    if re.match(r"^(PY|PHY|PYC|CY|CYC|ESC|ETC|PLC|PPC|ME|EE|EC|CV|AECC|AECP)\d", b):
        return "first_year_science_engineering"
    if b.startswith("CS"):
        return "programme_core"
    return "other"


# --------------------------------------------------------------------------- build steps

def _dominant_batch(result: ExtractionResult) -> Optional[str]:
    batches = Counter()
    for r in result.summary_rows or result.course_rows:
        p = parse_usn(r["usn_raw"])
        if p and p["entry_type"] == "Regular":
            batches[p["batch_cohort"]] += 1
    return batches.most_common(1)[0][0] if batches else None


def _term_fields(meta: Dict, filename_semester: Optional[int]) -> Dict:
    sem = meta.get("semester_label") or filename_semester
    ay = meta.get("academic_year")
    return {
        "semester": sem,
        "semester_source": "sheet_header" if meta.get("semester_label") else "filename",
        "academic_year": ay,
        "ay_start": int(ay[:4]) if ay else None,
        "exam_session": meta.get("exam_session"),
    }


def _enrich_usn(df: pd.DataFrame) -> pd.DataFrame:
    parsed = df["usn_raw"].map(parse_usn)
    for k in ["usn", "usn_suffix", "usn_year", "branch", "serial", "entry_type", "batch_cohort", "usn_contaminated"]:
        df[k] = parsed.map(lambda p, k=k: p[k] if p else None)
    df["usn_raw"] = df["usn_raw"].map(clean_usn_raw)
    df["usn_contaminated"] = df["usn_contaminated"].astype(bool)
    return df


def _schedule(df: pd.DataFrame) -> pd.DataFrame:
    batch_start = 2000 + pd.to_numeric(df["batch_cohort"], errors="coerce")
    expected = batch_start + (pd.to_numeric(df["semester"], errors="coerce") - 1) // 2
    df["expected_ay_start"] = expected
    df["registration_timing"] = np.select(
        [df["ay_start"] == expected, df["ay_start"] > expected, df["ay_start"] < expected],
        ["on_schedule", "later_than_schedule", "earlier_than_schedule"], default="unknown")
    df["term_index"] = df["ay_start"] * 2 + (pd.to_numeric(df["semester"], errors="coerce") % 2 == 0).astype(int)
    return df


def build(base_dir: str = config.PROJECT_ROOT, write: bool = True, run_nba_crosscheck: bool = True) -> Dict[str, object]:
    started = datetime.now().isoformat(timespec="seconds")
    files = discover_files(base_dir)
    inv = pd.DataFrame(files)
    groups = group_duplicates(files)

    extractions: Dict[str, ExtractionResult] = {}
    dup_rows: List[Dict] = []
    canonical: Dict[str, Dict] = {}
    for sha, members in groups.items():
        first = members[0]
        if not first["supported"]:
            continue
        res = extract_file(first["abs_path"])
        extractions[sha] = res
        dom = _dominant_batch(res)
        match = [m for m in members if m["folder_cohort"] == dom]
        chosen = match[0] if match else first
        canonical[sha] = chosen
        if len(members) > 1:
            for m in members:
                dup_rows.append({
                    "sha256": sha, "path": m["path"], "folder_cohort": m["folder_cohort"],
                    "dominant_student_batch_in_file": dom,
                    "is_canonical": m is chosen,
                    "canonical_path": chosen["path"],
                    "canonical_rule": "folder cohort == dominant batch" if match else "first path (no folder matched)",
                    "nba_parser_reads_as_cohort": m["folder_cohort"],
                    "nba_risk": ("official parser treats this copy as cohort "
                                 f"'{m['folder_cohort']}' data" if m["folder_cohort"] != dom else ""),
                })

    inv["is_canonical"] = inv.apply(lambda r: canonical.get(r["sha256"], {}).get("path") == r["path"], axis=1)
    inv["duplicate_group_size"] = inv["sha256"].map(lambda s: len(groups[s]))
    inv["dominant_student_batch"] = inv["sha256"].map(lambda s: _dominant_batch(extractions[s]) if s in extractions else None)

    course_frames, summary_frames, anomaly_rows, file_meta = [], [], [], []
    for sha, res in extractions.items():
        canon = canonical[sha]
        tf = _term_fields(res.meta, canon["filename_semester"])
        src = {"sha256": sha, "source_file": canon["path"], "source_folder": canon["folder"],
               "folder_cohort": canon["folder_cohort"], **tf}
        file_meta.append({
            **src, "mode": res.mode, "branch_dept": res.meta.get("branch_dept"),
            "filename_semester": canon["filename_semester"],
            "semester_matches_filename": tf["semester"] == canon["filename_semester"],
            "course_pages": res.pages_with_courses, "summary_pages": res.pages_with_summary,
            "course_rows_raw": len(res.course_rows), "summary_rows_raw": len(res.summary_rows),
            "anomalies": len(res.anomalies),
        })
        if res.course_rows:
            c = pd.DataFrame(res.course_rows)
            for k, v in src.items():
                c[k] = v
            course_frames.append(c)
        if res.summary_rows:
            s = pd.DataFrame(res.summary_rows)
            for k, v in src.items():
                s[k] = v
            summary_frames.append(s)
        for a in res.anomalies:
            anomaly_rows.append({"sha256": sha, "source_file": canon["path"], "type": a["type"],
                                 "ref": a["ref"], "detail": redact_detail(a["type"], a["detail"])})

    courses = pd.concat(course_frames, ignore_index=True)
    summary = pd.concat(summary_frames, ignore_index=True)
    anomalies = pd.DataFrame(anomaly_rows)
    files_df = pd.DataFrame(file_meta)

    # ---- enrich course rows
    courses = _enrich_usn(courses)
    courses["grade_class"] = courses["grade_raw"].map(classify_grade)
    courses["outcome"] = courses["grade_class"].map(outcome_for_class)
    courses["gp_numeric"] = pd.to_numeric(courses["gp_raw"], errors="coerce")
    courses["credits"] = pd.to_numeric(courses["credits_header"], errors="coerce")
    courses["grade_point_scale"] = courses["grade_raw"].map(scale_grade_point)
    with np.errstate(divide="ignore", invalid="ignore"):
        courses["grade_point_from_gp"] = np.where(courses["credits"] > 0,
                                                  courses["gp_numeric"] / courses["credits"], np.nan)
    courses["gp_consistent_with_scale"] = np.where(
        courses["grade_point_scale"].notna() & courses["gp_numeric"].notna() & courses["credits"].notna(),
        (courses["grade_point_scale"] * courses["credits"] - courses["gp_numeric"]).abs() < 0.01, np.nan)
    code = courses["course_code_raw"].map(parse_course_code).apply(pd.Series)
    courses = pd.concat([courses, code.drop(columns=["course_code_raw"])], axis=1)
    courses["course_category_heuristic"] = courses["base_code"].map(course_category_heuristic)
    courses = _schedule(courses)
    courses["record_id"] = (courses["sha256"].str[:10] + ":" + courses["source_ref"] + ":c"
                            + courses["column_index"].astype(str))

    # ---- within-file duplicates
    courses["_ck"] = courses["course_code_raw"].fillna("<missing>")
    exact_dup = courses.duplicated(["sha256", "usn", "_ck", "grade_raw", "gp_raw"], keep="first")
    n_exact_dups = int(exact_dup.sum())
    courses = courses[~exact_dup].copy()
    courses["conflicting_duplicate"] = courses.duplicated(["sha256", "usn", "_ck"], keep=False)
    courses = courses.drop(columns=["_ck"])

    # ---- enrich summary rows
    summary = _enrich_usn(summary)
    summary = _schedule(summary)
    s_exact = summary.duplicated(["sha256", "usn"] + [c for c in summary.columns if c in (
        "credits_acquired", "credits_registered", "sgpa", "cgpa", "cuml_points", "summary_status")], keep="first")
    n_summary_exact_dups = int(s_exact.sum())
    summary = summary[~s_exact].copy()
    summary["summary_duplicate_conflict"] = summary.duplicated(["sha256", "usn"], keep=False)
    summary_first = summary.drop_duplicates(["sha256", "usn"], keep="first")

    # ---- validation
    recon = reconcile(courses, summary_first)
    conflict_terms = set(map(tuple, courses.loc[courses["conflicting_duplicate"], ["sha256", "usn"]].values))
    if conflict_terms:
        mask = recon[["sha256", "usn"]].apply(tuple, axis=1).isin(conflict_terms)
        recon.loc[mask, "quarantine_reasons"] = recon.loc[mask, "quarantine_reasons"].map(
            lambda r: ";".join(filter(None, [r, "conflicting_course_rows"])))
        recon.loc[mask, "validation_status"] = "quarantined"
    # File-level gate: when many student-terms have a complete course set (V3 ok)
    # but wrong points (V1 fail), values are landing under the wrong course
    # columns - a systematic layout failure. Then even rows whose totals happen
    # to reconcile cannot be trusted course-by-course, so the whole file's
    # course-level data is quarantined.
    with_courses = recon[recon["n_course_rows"].fillna(0) > 0]
    rate = with_courses.groupby("sha256").apply(
        lambda d: (d["v3_registered"] & ~d["v1_points"]).sum() / max(int(d["v3_registered"].sum()), 1),
        include_groups=False)
    validated_share = with_courses.groupby("sha256")["validation_status"].apply(
        lambda s: float((s == "validated").mean()))
    unreliable = set(rate[rate > config.FILE_MISASSIGNMENT_THRESHOLD].index) |         set(validated_share[validated_share < config.FILE_MIN_VALIDATED_SHARE].index)
    file_gate = pd.DataFrame({"sha256": rate.index, "misassignment_rate": rate.values,
                              "validated_share_before_file_gate": validated_share.reindex(rate.index).values,
                              "file_layout_unreliable": rate.index.isin(unreliable)})
    if unreliable:
        mask = recon["sha256"].isin(unreliable) & (recon["n_course_rows"].fillna(0) > 0)
        recon.loc[mask, "quarantine_reasons"] = recon.loc[mask, "quarantine_reasons"].map(
            lambda r: ";".join(filter(None, [r, "file_layout_unreliable"])))
        recon.loc[mask, "validation_status"] = "quarantined"
    status = recon.set_index(["sha256", "usn"])[["validation_status", "quarantine_reasons"]]
    courses = courses.join(status, on=["sha256", "usn"])

    validated = courses[courses["validation_status"] == "validated"].copy()
    quarantined = courses[courses["validation_status"] != "validated"].copy()

    # ---- attempt numbering (validated records only)
    validated = validated.sort_values(["usn", "base_code", "term_index", "source_ref"])
    validated["observed_attempt_no"] = validated.groupby(["usn", "base_code"])["term_index"].rank(method="dense").astype(int)
    validated["n_observed_attempts"] = validated.groupby(["usn", "base_code"])["term_index"].transform("nunique")
    validated["same_term_multiple_variants"] = validated.duplicated(["usn", "base_code", "term_index"], keep=False)
    first_timing = validated[validated["observed_attempt_no"] == 1].groupby(["usn", "base_code"])["registration_timing"].first()
    validated["first_attempt_possibly_unobserved"] = validated.set_index(["usn", "base_code"]).index.map(
        lambda k: first_timing.get(k) == "later_than_schedule")

    # ---- student-term table (summary rows + validation outcome)
    st = summary_first.merge(
        recon[["sha256", "usn", "validation_status", "quarantine_reasons", "n_course_rows", "sum_gp",
               "sum_credits", "sum_credits_pass", "v1_points", "v2_acquired", "v3_registered",
               "i1_cumulative_credits", "i2_sgpa_formula", "i3_cgpa_formula", "n_unknown_grades"]],
        on=["sha256", "usn"], how="left")

    # ---- reports
    unknown = _unknown_grade_report(courses)
    scale_check = _grade_scale_report(courses)
    by_file = summarise_by_file(recon, files_df).merge(file_gate, on="sha256", how="left")
    unknown = _add_acquisition_evidence(unknown, courses, recon)
    consolidated = _consolidated_crosscheck(st)
    nba_check = (_nba_parser_crosscheck(st, base_dir, dict(zip(inv["path"], inv["sha256"])))
                 if run_nba_crosscheck else pd.DataFrame())
    catalog = _course_catalog(validated)

    course_cols = [
        "record_id", "usn", "usn_raw", "usn_suffix", "usn_contaminated", "entry_type", "batch_cohort", "usn_year",
        "branch", "serial", "semester", "semester_source", "academic_year", "ay_start", "exam_session", "term_index",
        "expected_ay_start", "registration_timing", "course_code_raw", "scheme_prefix", "scheme_year", "base_code",
        "variant_tag", "code_parse_ok", "course_title", "course_category_heuristic", "ltps", "credits",
        "grade_raw", "grade_class", "outcome", "gp_raw", "gp_numeric", "grade_point_scale", "grade_point_from_gp",
        "gp_consistent_with_scale", "observed_attempt_no", "n_observed_attempts", "same_term_multiple_variants",
        "first_attempt_possibly_unobserved", "source_mode", "source_file", "source_folder",
        "sha256", "source_ref", "column_index"]
    q_cols = [c for c in course_cols if c in quarantined.columns] + ["validation_status", "quarantine_reasons", "conflicting_duplicate"]
    st_cols = ["usn", "usn_raw", "usn_contaminated", "entry_type", "batch_cohort", "semester", "academic_year", "ay_start",
               "registration_timing", "summary_status", "credits_acquired", "credits_registered", "sgpa", "cgpa",
               "tgp_prev", "tcre_prev", "cuml_points", "cuml_credits", "cuml_reg_credits", "summary_duplicate_conflict",
               "validation_status", "quarantine_reasons", "n_course_rows", "sum_gp", "sum_credits", "sum_credits_pass",
               "v1_points", "v2_acquired", "v3_registered", "i1_cumulative_credits", "i2_sgpa_formula",
               "i3_cgpa_formula", "n_unknown_grades", "source_file", "sha256", "source_ref"]

    out = {
        "inventory": inv.drop(columns=["abs_path"]),
        "duplicates": pd.DataFrame(dup_rows),
        "files": files_df,
        "by_file": by_file,
        "course_records": validated[course_cols],
        "quarantined_course_records": quarantined[q_cols],
        "student_terms": st[st_cols],
        "anomalies": anomalies,
        "unknown_grades": unknown,
        "grade_scale_check": scale_check,
        "consolidated_crosscheck": consolidated,
        "nba_parser_crosscheck": nba_check,
        "course_catalog": catalog,
        "stats": {
            "started": started,
            "files_total": len(inv), "files_unique": len(groups),
            "files_duplicate_copies": int(len(inv) - len(groups)),
            "course_rows_extracted": int(len(courses) + n_exact_dups),
            "course_rows_exact_duplicates_removed": n_exact_dups,
            "course_rows_after_dedup": int(len(courses)),
            "course_rows_validated": int(len(validated)),
            "course_rows_quarantined": int(len(quarantined)),
            "summary_rows_exact_duplicates_removed": n_summary_exact_dups,
            "student_terms": int(len(st)),
            "student_terms_validated": int((st["validation_status"] == "validated").sum()),
            "student_terms_quarantined": int((st["validation_status"] == "quarantined").sum()),
            "student_terms_summary_only": int((st["validation_status"] == "summary_only").sum()),
            "course_only_student_terms_without_summary": int((recon["quarantine_reasons"].str.contains("no_summary_row")).sum()),
            "quarantine_reason_counts": reason_counts(recon),
            "unique_students_validated": int(validated["usn"].nunique()),
        },
    }
    if write:
        _write_outputs(out)
    return out


# --------------------------------------------------------------------------- report builders

def _unknown_grade_report(courses: pd.DataFrame) -> pd.DataFrame:
    c = courses[courses["grade_class"].isin(["unknown", "legacy_unverified"])]
    if c.empty:
        return pd.DataFrame()
    rows = []
    for g, d in c.groupby("grade_raw"):
        gp_vals = d["gp_numeric"].dropna()
        rows.append({
            "grade_code": g, "grade_class": d["grade_class"].iloc[0], "occurrences": len(d),
            "students": d["usn"].nunique(), "files": d["source_file"].nunique(),
            "gp_blank": int(d["gp_raw"].isna().sum()), "gp_zero": int((gp_vals == 0).sum()),
            "gp_positive": int((gp_vals > 0).sum()),
            "derived_grade_points_seen": ", ".join(sorted({f"{v:g}" for v in d["grade_point_from_gp"].dropna()})),
            "credits_seen": ", ".join(sorted({f"{v:g}" for v in d["credits"].dropna()})),
            "in_validated_student_terms": int((d["validation_status"] == "validated").sum()),
            "cohorts_of_students": ", ".join(sorted(d["batch_cohort"].dropna().unique())),
            "example_courses": ", ".join(d["course_code_raw"].dropna().astype(str).unique()[:6]),
            "example_refs": "; ".join((d["source_file"] + "@" + d["source_ref"]).head(3)),
            "treatment": "kept raw; outcome='unknown'; excluded from pass/fail targets until verified",
        })
    return pd.DataFrame(rows).sort_values("occurrences", ascending=False)


def _add_acquisition_evidence(unknown: pd.DataFrame, courses: pd.DataFrame, recon: pd.DataFrame) -> pd.DataFrame:
    """Evidence (not a rule) on whether an unverified code earns credits.
    Uses student-terms whose points (V1) and registered credits (V3) reconcile, so
    the course set and values are trustworthy. The gap CA - credits(verified passes)
    is then compared with the credits carried by unverified-code rows in that term:
      gap == those credits -> the codes behaved as 'credits acquired'
      gap == 0             -> the codes behaved as 'not acquired'."""
    if unknown.empty:
        return unknown
    ok = recon[recon["v1_points"] & recon["v3_registered"]][["sha256", "usn", "credits_acquired", "sum_credits_pass"]]
    unk = courses[courses["grade_class"].isin(["unknown", "legacy_unverified"])]
    j = unk.merge(ok, on=["sha256", "usn"], how="inner")
    term_unk = j.groupby(["sha256", "usn"])["credits"].transform("sum")
    gap = j["credits_acquired"] - j["sum_credits_pass"]
    # Zero-credit rows cannot discriminate between the two behaviours.
    j["behaves"] = np.select([term_unk.abs() < 0.01, (gap - term_unk).abs() < 0.01, gap.abs() < 0.01],
                             ["inconclusive", "acquired", "not_acquired"], default="inconclusive")
    ev = j.groupby(["grade_raw", "behaves"]).size().unstack(fill_value=0)
    for col in ("acquired", "not_acquired", "inconclusive"):
        if col not in ev:
            ev[col] = 0
    ev = ev.rename(columns={"acquired": "evidence_behaves_as_acquired",
                            "not_acquired": "evidence_behaves_as_not_acquired",
                            "inconclusive": "evidence_inconclusive"})
    return unknown.merge(ev, left_on="grade_code", right_index=True, how="left").fillna(
        {"evidence_behaves_as_acquired": 0, "evidence_behaves_as_not_acquired": 0, "evidence_inconclusive": 0})


def _grade_scale_report(courses: pd.DataFrame) -> pd.DataFrame:
    c = courses[courses["grade_point_scale"].notna() & courses["gp_numeric"].notna() & courses["credits"].notna()]
    rows = []
    for g, d in c.groupby("grade_raw"):
        rows.append({"grade": g, "scale_grade_point": d["grade_point_scale"].iloc[0], "rows": len(d),
                     "gp_equals_scale_x_credits": int(d["gp_consistent_with_scale"].astype(bool).sum()),
                     "pct_consistent": round(100 * d["gp_consistent_with_scale"].astype(bool).mean(), 2)})
    return pd.DataFrame(rows)


def _course_catalog(v: pd.DataFrame) -> pd.DataFrame:
    if v.empty:
        return pd.DataFrame()
    g = v.groupby(["course_code_raw", "base_code", "scheme_year", "variant_tag", "ltps", "credits"], dropna=False)
    cat = g.agg(course_title=("course_title", lambda s: s.dropna().mode().iloc[0] if s.notna().any() else None),
                category_heuristic=("course_category_heuristic", "first"),
                semesters=("semester", lambda s: ",".join(map(str, sorted(s.dropna().unique())))),
                academic_years=("academic_year", lambda s: ",".join(sorted(s.dropna().unique()))),
                records=("record_id", "size"), students=("usn", "nunique")).reset_index()
    return cat.sort_values(["base_code", "course_code_raw"])


def _read_consolidated() -> pd.DataFrame:
    path = config.CONSOLIDATED_SUMMARY_XLSX
    if not os.path.exists(path):
        return pd.DataFrame()
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    out = []
    try:
        for name in wb.sheetnames:
            m = re.match(r"^(\d{2})-(\d{2})$", name)
            if not m:
                continue
            rows = list(wb[name].iter_rows(values_only=True))
            hdr_idx = next((i for i, r in enumerate(rows[:5]) if sum(1 for v in r if str(v).strip().upper() == "USN") >= 2), None)
            if hdr_idx is None:
                continue
            hdr = rows[hdr_idx]
            usn_cols = [j for j, v in enumerate(hdr) if str(v).strip().upper() == "USN"]
            for sem_i, j in enumerate(usn_cols, start=1):
                labels = {}
                for k in range(j + 1, min(j + 6, len(hdr))):
                    lab = re.sub(r"\s+", "", str(hdr[k] or "")).upper()
                    if lab in ("CA", "CR", "SGPA", "CGPA"):
                        labels.setdefault(lab, []).append(k)
                fields = {lab: cols[0] for lab, cols in labels.items() if len(cols) == 1}
                ambiguous = sorted(lab for lab, cols in labels.items() if len(cols) > 1)
                for r in rows[hdr_idx + 1:]:
                    if j >= len(r):
                        continue
                    p = parse_usn(r[j])
                    if not p:
                        continue
                    rec = {"sheet": name, "sheet_cohort": m.group(1), "semester": sem_i, "usn": p["usn"],
                           "ambiguous_headers": ",".join(ambiguous)}
                    for lab, k in fields.items():
                        rec[f"cons_{lab.lower()}"] = r[k] if k < len(r) else None
                    out.append(rec)
    finally:
        wb.close()
    return pd.DataFrame(out)


def _consolidated_crosscheck(st: pd.DataFrame) -> pd.DataFrame:
    cons = _read_consolidated()
    if cons.empty:
        return cons
    s = st[st["summary_status"] == "ok"].copy()
    s = s[s["registration_timing"] == "on_schedule"]
    s["sheet_cohort"] = s["batch_cohort"]
    j = cons.merge(s, on=["sheet_cohort", "semester", "usn"], how="inner")
    rows = []
    for (coh, sem), d in j.groupby(["sheet_cohort", "semester"]):
        rec = {"cohort": coh, "semester": sem, "matched_students": len(d),
               "ambiguous_headers": d["ambiguous_headers"].iloc[0]}
        for f, sf in (("ca", "credits_acquired"), ("cr", "credits_registered"), ("sgpa", "sgpa"), ("cgpa", "cgpa")):
            col = f"cons_{f}"
            if col not in d:
                rec[f"{f}_agree_pct"] = None
                continue
            a = pd.to_numeric(d[col], errors="coerce")
            ok = (a - d[sf]).abs() < 0.006
            comparable = a.notna()
            rec[f"{f}_comparable"] = int(comparable.sum())
            rec[f"{f}_agree_pct"] = round(100 * ok[comparable].mean(), 2) if comparable.any() else None
        rows.append(rec)
    return pd.DataFrame(rows)


def _nba_parser_crosscheck(st: pd.DataFrame, base_dir: str, path_to_sha: Dict[str, str]) -> pd.DataFrame:
    """Compare per-(cohort, semester) student counts with the official parser's Z.
    Read-only use of src.parser; nothing in the NBA pipeline is changed."""
    try:
        import contextlib
        import io
        from src.parser import scan_all_batch_folders
        with contextlib.redirect_stdout(io.StringIO()):
            nba = scan_all_batch_folders(base_dir)
    except Exception as e:  # pragma: no cover
        return pd.DataFrame([{"error": str(e)}])
    rows = []
    for coh, sems in nba.items():
        for sem, res in sems.items():
            path = os.path.relpath(res["filepath"], base_dir).replace("\\", "/")
            # count the same population the official parser counts in this file
            d_all = st[st["sha256"] == path_to_sha.get(path)]
            # Same population rule as src/parser.py: regular students of the cohort,
            # plus lateral entrants of that batch from Sem III on. Unlike the
            # official parser, TAL/incomplete summary rows are counted here too.
            pop = d_all[(d_all["batch_cohort"] == coh) & ((d_all["entry_type"] == "Regular") | (sem >= 3))]
            ok = pop[pop["summary_status"] == "ok"]
            rows.append({"cohort": coh, "semester": sem, "nba_parser_file": path, "nba_Z": res["Z"],
                         "ml_rows_same_population": int(len(pop)),
                         "ml_rows_same_population_status_ok": int(len(ok)),
                         "difference_status_ok_minus_Z": int(len(ok) - res["Z"]),
                         "folder_cohort_matches_students": bool(len(pop) > 1 or res["Z"] > 1)})
    return pd.DataFrame(rows).sort_values(["cohort", "semester"])


# --------------------------------------------------------------------------- writing

def _write_outputs(out: Dict[str, object]) -> None:
    os.makedirs(config.ML_DATA_DIR, exist_ok=True)
    os.makedirs(config.ML_QUARANTINE_DIR, exist_ok=True)
    os.makedirs(config.ML_REPORTS_DIR, exist_ok=True)
    out["course_records"].to_csv(os.path.join(config.ML_DATA_DIR, "course_records.csv"), index=False)
    out["student_terms"].to_csv(os.path.join(config.ML_DATA_DIR, "student_terms.csv"), index=False)
    out["course_catalog"].to_csv(os.path.join(config.ML_DATA_DIR, "course_catalog.csv"), index=False)
    out["quarantined_course_records"].to_csv(os.path.join(config.ML_QUARANTINE_DIR, "quarantined_course_records.csv"), index=False)
    st = out["student_terms"]
    st[st["validation_status"] == "quarantined"].to_csv(
        os.path.join(config.ML_QUARANTINE_DIR, "quarantined_student_terms.csv"), index=False)
    for name in ("inventory", "duplicates", "by_file", "anomalies", "unknown_grades", "grade_scale_check",
                 "consolidated_crosscheck", "nba_parser_crosscheck"):
        out[name].to_csv(os.path.join(config.ML_REPORTS_DIR, f"{name}.csv"), index=False)
    manifest = dict(out["stats"])
    manifest["finished"] = datetime.now().isoformat(timespec="seconds")
    manifest["source_files"] = out["inventory"][["path", "sha256", "is_canonical"]].to_dict("records")
    with open(os.path.join(config.ML_DATA_DIR, "dataset_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, default=str)


if __name__ == "__main__":
    from src.ml.reporting import write_report
    res = build()
    print(json.dumps(res["stats"], indent=2, default=str))
    print("report:", write_report(res))
