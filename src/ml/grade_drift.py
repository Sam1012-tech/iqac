"""
grade_drift.py - Phase 5C: course-level grade distributions across cohorts.

Course equivalence
------------------
The same base code can carry different content in different schemes (e.g. CS44:
Data Communication & Networking up to batch 23, Operating Systems for batch 24)
and titles are printed inconsistently ("&" vs "and", broken words). Courses are
therefore grouped by base code AND normalised title: titles are lower-cased,
'&' -> 'and', non-alphanumerics removed, and titles within a base code whose
similarity ratio is >= TITLE_SIMILARITY are treated as the same course. A base
code that splits into several title groups is listed as a curriculum change and
its versions are never compared with each other.

What is compared
----------------
First attempts, on schedule (each batch's own regular sitting of the course),
all entry types. Per (course group, batch):
  * grade distribution over graded results, collapsed to O, A+, A, B+, B, C/P, F
  * F rate, mean grade point, NE rate and rate of unverified codes (DX etc.)
Tests: chi-square across batches (Cramer's V), and each batch's F rate vs the
other batches (Fisher). Holm adjustment across all courses within each family.

Flagging for faculty / IQAC review (not conclusions)
  * distribution shift: Holm p < 0.05 and Cramer's V >= 0.15
  * F-rate outlier batch: Holm p < 0.05 and |difference| >= 5 percentage points
A flag says only that grades differed. It does not say whether teaching,
assessment, student intake, the paper, or grading practice changed, and must not
be read as a change in examination difficulty.
"""

import difflib
import os
import re
from typing import Dict, List

import numpy as np
import pandas as pd

from src.ml import config
from src.ml.stats_utils import chi2_cramers_v, fisher_2x2, holm

OUT_DIR = os.path.join(config.ML_REPORTS_DIR, "drift")
TITLE_SIMILARITY = 0.85
MIN_PER_BATCH = 30
GRADE_BINS = ["O", "A+", "A", "B+", "B", "C/P", "F"]
FLAG_V = 0.15
FLAG_PP = 0.05


def norm_title(t) -> str:
    if not isinstance(t, str):
        return ""
    t = t.lower().replace("&", "and")
    t = re.sub(r"\blaboratory\b|\blab\b", "", t)
    return re.sub(r"[^a-z0-9]", "", t)


def assign_groups(d: pd.DataFrame) -> pd.DataFrame:
    """Add `course_group` (base code + title version) and `title_version`."""
    d = d.copy()
    d["title_norm"] = d["course_title"].map(norm_title)
    group_of = {}
    for base, g in d.groupby("base_code"):
        # most frequent spelling first, so it becomes the representative
        titles = g["title_norm"].value_counts().index.tolist()
        reps: List[str] = []
        for t in titles:
            match = next((r for r in reps if difflib.SequenceMatcher(None, t, r).ratio() >= TITLE_SIMILARITY), None)
            if match is None:
                reps.append(t)
                match = t
            group_of[(base, t)] = match
        for i, r in enumerate(reps):
            for k in [k for k, v in group_of.items() if k[0] == base and v == r]:
                group_of[k] = (r, i + 1)
    d["title_version"] = [group_of[(b, t)][1] for b, t in zip(d["base_code"], d["title_norm"])]
    d["course_group"] = d["base_code"] + "#v" + d["title_version"].astype(str)
    return d


def _bin(g: str) -> str:
    return "C/P" if g in ("C", "P") else g


def run(write: bool = True) -> Dict[str, object]:
    cr = pd.read_csv(os.path.join(config.ML_DATA_DIR, "course_records.csv"), dtype={"batch_cohort": str},
                     low_memory=False)
    cr["batch_cohort"] = cr["batch_cohort"].str.zfill(2)
    d = cr[(cr["registration_timing"] == "on_schedule") & (cr["observed_attempt_no"] == 1)].copy()
    d = assign_groups(d)

    versions = (d.groupby(["base_code", "course_group"])
                .agg(title=("course_title", lambda s: s.mode().iloc[0] if s.notna().any() else ""),
                     batches=("batch_cohort", lambda s: ",".join(sorted(s.unique()))),
                     codes=("course_code_raw", lambda s: ", ".join(sorted(s.dropna().unique())[:6])),
                     students=("usn", "nunique")).reset_index())
    n_versions = versions.groupby("base_code")["course_group"].nunique()
    changes = versions[versions["base_code"].isin(n_versions[n_versions > 1].index)]

    per_batch_rows, summary_rows, batch_tests = [], [], []
    for grp, g in d.groupby("course_group"):
        graded = g[g["grade_class"].isin(["graded_pass", "graded_fail"])]
        counts = graded.groupby("batch_cohort").size()
        keep = counts[counts >= MIN_PER_BATCH].index.tolist()
        for b, gb in g.groupby("batch_cohort"):
            gg = gb[gb["grade_class"].isin(["graded_pass", "graded_fail"])]
            dist = gg["grade_raw"].map(_bin).value_counts(normalize=True)
            per_batch_rows.append({
                "course_group": grp, "base_code": g["base_code"].iloc[0], "batch": b,
                "semester": int(gb["semester"].mode().iloc[0]), "attempts": len(gb), "graded": len(gg),
                "F_rate": (gg["grade_raw"] == "F").mean() if len(gg) else np.nan,
                "mean_grade_point": gg["grade_point_scale"].mean(),
                "NE_rate": (gb["grade_raw"] == "NE").mean(), "AB_rate": (gb["grade_raw"] == "AB").mean(),
                "unverified_code_rate": (gb["outcome"] == "unknown").mean(),
                "share_lateral": (gb["entry_type"] == "Lateral").mean(),
                **{f"share_{k}": dist.get(k, 0.0) for k in GRADE_BINS},
                "compared": b in keep})
        if len(keep) < 2:
            continue
        gk = graded[graded["batch_cohort"].isin(keep)]
        table = pd.crosstab(gk["batch_cohort"], gk["grade_raw"].map(_bin)).reindex(columns=GRADE_BINS, fill_value=0)
        chi2, p, v = chi2_cramers_v(table.values)
        fr = gk.groupby("batch_cohort")["grade_raw"].apply(lambda s: (s == "F").mean())
        summary_rows.append({"course_group": grp, "base_code": g["base_code"].iloc[0],
                             "title": versions.set_index("course_group").loc[grp, "title"],
                             "semester": int(g["semester"].mode().iloc[0]), "batches": ",".join(keep),
                             "n_graded": len(gk), "F_rate_min": fr.min(), "F_rate_max": fr.max(),
                             "mean_gp_min": gk.groupby("batch_cohort")["grade_point_scale"].mean().min(),
                             "mean_gp_max": gk.groupby("batch_cohort")["grade_point_scale"].mean().max(),
                             "chi2": chi2, "p_chi2": p, "cramers_v": v})
        for b in keep:
            ib, ob = gk[gk["batch_cohort"] == b], gk[gk["batch_cohort"] != b]
            k1, k2 = int((ib["grade_raw"] == "F").sum()), int((ob["grade_raw"] == "F").sum())
            orr, pf = fisher_2x2(k1, len(ib), k2, len(ob))
            batch_tests.append({"course_group": grp, "batch": b, "F_rate_batch": k1 / len(ib),
                                "F_rate_other_batches": k2 / len(ob), "difference_pp": 100 * (k1 / len(ib) - k2 / len(ob)),
                                "odds_ratio": orr, "p_fisher": pf})

    summ = pd.DataFrame(summary_rows)
    summ["p_chi2_holm"] = holm(summ["p_chi2"])
    summ["flag_distribution_shift"] = (summ["p_chi2_holm"] < 0.05) & (summ["cramers_v"] >= FLAG_V)
    bt = pd.DataFrame(batch_tests)
    bt["p_fisher_holm"] = holm(bt["p_fisher"])
    bt["flag_F_rate_outlier"] = (bt["p_fisher_holm"] < 0.05) & (bt["difference_pp"].abs() >= 100 * FLAG_PP)
    flagged_batches = bt[bt["flag_F_rate_outlier"]].groupby("course_group")["batch"].apply(lambda s: ",".join(s))
    summ["F_rate_outlier_batches"] = summ["course_group"].map(flagged_batches).fillna("")
    summ["flag_for_review"] = summ["flag_distribution_shift"] | (summ["F_rate_outlier_batches"] != "")
    per_batch = pd.DataFrame(per_batch_rows)

    # recording-code changes that can masquerade as drift
    code_shift = (d.groupby("batch_cohort")["grade_raw"]
                  .apply(lambda s: pd.Series({c: int((s == c).sum()) for c in ["NE", "DX", "Pass", "PP", "AB"]}))
                  .unstack())
    out = {"summary": summ.sort_values(["flag_for_review", "cramers_v"], ascending=[False, False]),
           "per_batch": per_batch, "batch_tests": bt, "curriculum_changes": changes,
           "versions": versions, "recording_codes_by_batch": code_shift.reset_index()}
    if write:
        os.makedirs(OUT_DIR, exist_ok=True)
        for k, v in out.items():
            v.to_csv(os.path.join(OUT_DIR, f"{k}.csv"), index=False)
        out["report"] = write_report(out)
    return out


def write_report(out: Dict[str, object]) -> str:
    from src.ml.reporting import md_table
    r3 = lambda x: x.round(3)
    s = out["summary"]
    flagged = s[s["flag_for_review"]]
    pb = out["per_batch"]
    P: List[str] = [
        "# Phase 5C - Curriculum and grade-drift analysis\n",
        "Generated by `python -m src.ml.grade_drift`. First attempts in each batch's on-schedule sitting. "
        "**A flag means grades differed between batches; it is not evidence that the examination became "
        "easier or harder.** Intake, teaching, assessment pattern, grading practice and recording codes can "
        "all change grade distributions.\n",
        "## Curriculum changes detected (same base code, different course)\n",
        "These versions are analysed separately and never compared with each other.\n",
        md_table(out["curriculum_changes"], ["base_code", "course_group", "title", "batches", "codes", "students"]),
        "## Recording-code changes across batches\n",
        "NE stops and DX starts at batch 24, and Pass is replaced by PP at batch 24. Rates of these codes "
        "therefore are not comparable across that boundary and are not used as drift signals.\n",
        md_table(out["recording_codes_by_batch"]),
        f"## Courses flagged for review ({len(flagged)} of {len(s)} compared)\n",
        f"Rules: distribution shift = Holm p < 0.05 and Cramer's V >= {FLAG_V}; F-rate outlier batch = Holm "
        f"p < 0.05 and |difference| >= {int(FLAG_PP * 100)} percentage points vs other batches. Only batches "
        f"with >= {MIN_PER_BATCH} graded first attempts are compared.\n",
        md_table(r3(flagged), ["course_group", "title", "semester", "batches", "n_graded", "F_rate_min", "F_rate_max",
                               "mean_gp_min", "mean_gp_max", "cramers_v", "p_chi2_holm", "F_rate_outlier_batches"]),
        "### Per-batch detail for flagged courses\n",
        md_table(r3(pb[pb["course_group"].isin(flagged["course_group"]) & pb["compared"]]),
                 ["course_group", "batch", "graded", "F_rate", "mean_grade_point", "share_O", "share_A+",
                  "share_A", "share_B+", "share_B", "share_C/P", "share_F", "NE_rate", "unverified_code_rate"]),
        "## All compared courses\n",
        md_table(r3(s), ["course_group", "title", "semester", "batches", "n_graded", "F_rate_min", "F_rate_max",
                         "cramers_v", "p_chi2_holm", "flag_for_review"]),
        "## Limitations\n",
        "* Grade-point means use the current 10-point scale; legacy grades and unverified codes are excluded.\n"
        "* The batch-24 Sem I course data are largely missing and the batch-23 Sem I sheet is quarantined, so "
        "Sem I courses are compared for fewer batches.\n"
        "* Title matching is automatic; the version table should be checked by faculty before conclusions.\n",
    ]
    path = os.path.join(OUT_DIR, "drift_report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(P))
    return path


if __name__ == "__main__":
    o = run()
    print("report:", o["report"])
