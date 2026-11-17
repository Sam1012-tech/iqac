"""
lateral_analysis.py - Phase 5B: regular vs lateral-entry academic progression.

Descriptive and non-parametric analysis only; no predictive model.

Comparisons (batches 21-24, from Sem III, the first semester laterals attend):
  * SGPA per semester (on-schedule summary rows): Mann-Whitney U + Cliff's delta
  * mean SGPA over Sem III-VI per student (batches with Sem VI)
  * semester backlog: share with credits registered > credits acquired (Fisher)
  * first-attempt F rate per Sem III/IV core course (Fisher)
  * progression: share of students with an on-schedule Sem III row who also have
    on-schedule rows for later semesters; count of later-than-schedule registrations
  * AM31/AM41 (bridge mathematics for laterals): outcome counts
CGPA is NOT compared directly: a lateral's CGPA covers Sem III onward while a
regular student's covers Sem I onward, so the two are not on the same basis.

p-values are Holm-adjusted within each family of tests. Per-batch differences
are shown so that a pooled difference driven by one batch is visible.
Group differences are associations; they do not show that lateral entry causes
any outcome (prior preparation, diploma background, bridge courses, timing and
cohort composition all differ).
"""

import os
from typing import Dict, List

import numpy as np
import pandas as pd

from src.ml import config
from src.ml.stats_utils import cliffs_delta, fisher_2x2, holm, mann_whitney, wilson_ci

OUT_DIR = os.path.join(config.ML_REPORTS_DIR, "lateral")
BATCHES = ["21", "22", "23", "24"]


def _load():
    st = pd.read_csv(os.path.join(config.ML_DATA_DIR, "student_terms.csv"), dtype={"batch_cohort": str})
    cr = pd.read_csv(os.path.join(config.ML_DATA_DIR, "course_records.csv"), dtype={"batch_cohort": str},
                     low_memory=False)
    st["batch_cohort"] = st["batch_cohort"].str.zfill(2)
    cr["batch_cohort"] = cr["batch_cohort"].str.zfill(2)
    return st, cr


def sgpa_by_semester(st: pd.DataFrame) -> pd.DataFrame:
    s = st[(st["registration_timing"] == "on_schedule") & (st["summary_status"] == "ok")
           & st["batch_cohort"].isin(BATCHES) & (st["semester"] >= 3)]
    rows = []
    for sem, g in s.groupby("semester"):
        reg, lat = g[g["entry_type"] == "Regular"], g[g["entry_type"] == "Lateral"]
        _, p = mann_whitney(lat["sgpa"], reg["sgpa"])
        bl_r = int((reg["credits_registered"] > reg["credits_acquired"]).sum())
        bl_l = int((lat["credits_registered"] > lat["credits_acquired"]).sum())
        orr, pb = fisher_2x2(bl_l, len(lat), bl_r, len(reg))
        per_batch = []
        for b, gb in g.groupby("batch_cohort"):
            r, l = gb[gb["entry_type"] == "Regular"]["sgpa"], gb[gb["entry_type"] == "Lateral"]["sgpa"]
            if len(l) and len(r):
                per_batch.append(f"{b}:{l.median() - r.median():+.2f}")
        rows.append({"semester": sem, "n_regular": len(reg), "n_lateral": len(lat),
                     "median_sgpa_regular": reg["sgpa"].median(), "median_sgpa_lateral": lat["sgpa"].median(),
                     "mean_sgpa_regular": reg["sgpa"].mean(), "mean_sgpa_lateral": lat["sgpa"].mean(),
                     "cliffs_delta_lateral_vs_regular": cliffs_delta(lat["sgpa"], reg["sgpa"]),
                     "p_mannwhitney": p,
                     "median_diff_by_batch": ", ".join(per_batch),
                     "backlog_rate_regular": bl_r / len(reg) if len(reg) else np.nan,
                     "backlog_rate_lateral": bl_l / len(lat) if len(lat) else np.nan,
                     "backlog_odds_ratio": orr, "p_fisher_backlog": pb})
    out = pd.DataFrame(rows)
    out["p_mannwhitney_holm"] = holm(out["p_mannwhitney"])
    out["p_fisher_backlog_holm"] = holm(out["p_fisher_backlog"])
    return out


def mean_sgpa_3_to_6(st: pd.DataFrame) -> pd.DataFrame:
    s = st[(st["registration_timing"] == "on_schedule") & (st["summary_status"] == "ok")
           & st["semester"].between(3, 6) & st["batch_cohort"].isin(BATCHES)]
    w = s.pivot_table(index=["usn", "batch_cohort", "entry_type"], columns="semester", values="sgpa")
    w = w.dropna().mean(axis=1).rename("mean_sgpa_3_6").reset_index()
    rows = []
    for scope, g in [("all batches", w)] + [(f"batch {b}", gb) for b, gb in w.groupby("batch_cohort")]:
        reg, lat = g[g.entry_type == "Regular"]["mean_sgpa_3_6"], g[g.entry_type == "Lateral"]["mean_sgpa_3_6"]
        _, p = mann_whitney(lat, reg)
        rows.append({"scope": scope, "n_regular": len(reg), "n_lateral": len(lat),
                     "median_regular": reg.median(), "median_lateral": lat.median(),
                     "cliffs_delta": cliffs_delta(lat, reg), "p_mannwhitney": p})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_mannwhitney"])
    return out


def course_failure(cr: pd.DataFrame) -> pd.DataFrame:
    d = cr[cr["semester"].isin([3, 4]) & (cr["registration_timing"] == "on_schedule")
           & (cr["observed_attempt_no"] == 1) & cr["batch_cohort"].isin(BATCHES)
           & cr["course_category_heuristic"].isin(["programme_core", "mathematics"])
           & cr["grade_class"].isin(["graded_pass", "graded_fail"])]
    rows = []
    for (base, sem), g in d.groupby(["base_code", "semester"]):
        reg, lat = g[g.entry_type == "Regular"], g[g.entry_type == "Lateral"]
        if len(lat) < 10 or len(reg) < 30:
            continue
        kr, kl = int((reg.grade_raw == "F").sum()), int((lat.grade_raw == "F").sum())
        orr, p = fisher_2x2(kl, len(lat), kr, len(reg))
        rows.append({"course": base, "semester": sem,
                     "titles": " / ".join(sorted(g["course_title"].dropna().unique())[:3]),
                     "n_regular": len(reg), "F_regular": kr, "F_rate_regular": kr / len(reg),
                     "n_lateral": len(lat), "F_lateral": kl, "F_rate_lateral": kl / len(lat),
                     "F_rate_lateral_ci": "%.3f-%.3f" % wilson_ci(kl, len(lat)),
                     "mean_gp_regular": reg["grade_point_scale"].mean(),
                     "mean_gp_lateral": lat["grade_point_scale"].mean(),
                     "odds_ratio": orr, "p_fisher": p})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = holm(out["p_fisher"])
    return out


def progression(st: pd.DataFrame, cr: pd.DataFrame) -> pd.DataFrame:
    s = st[(st["summary_status"] != "incomplete") & st["batch_cohort"].isin(BATCHES)]
    on = s[s["registration_timing"] == "on_schedule"]
    base = on[on["semester"] == 3][["usn", "batch_cohort", "entry_type"]].drop_duplicates()
    max_sem = on.groupby("batch_cohort")["semester"].max()
    rows = []
    for b, g in base.groupby("batch_cohort"):
        for target_sem in range(4, int(max_sem[b]) + 1):
            reached = set(on[(on["batch_cohort"] == b) & (on["semester"] == target_sem)]["usn"])
            for et, ge in g.groupby("entry_type"):
                k = int(ge["usn"].isin(reached).sum())
                rows.append({"batch": b, "entry_type": et, "semester": target_sem, "started_sem3": len(ge),
                             "on_schedule_in_semester": k, "rate": k / len(ge)})
    prog = pd.DataFrame(rows)
    late = cr[(cr["registration_timing"] == "later_than_schedule") & cr["batch_cohort"].isin(BATCHES)]
    late_students = late.groupby("usn").size()
    base["late_registrations"] = base["usn"].map(late_students).fillna(0)
    lr = base.groupby("entry_type").agg(students=("usn", "size"),
                                        with_any_late_registration=("late_registrations", lambda x: int((x > 0).sum())))
    lr["rate"] = lr["with_any_late_registration"] / lr["students"]
    reg, lat = lr.loc["Regular"], lr.loc["Lateral"]
    orr, p = fisher_2x2(int(lat.with_any_late_registration), int(lat.students),
                        int(reg.with_any_late_registration), int(reg.students))
    lr["odds_ratio_lateral_vs_regular"] = orr
    lr["p_fisher"] = p
    return prog, lr.reset_index()


def bridge_courses(cr: pd.DataFrame) -> pd.DataFrame:
    d = cr[cr["base_code"].isin(["AM31", "AM41"])]
    return d.groupby(["base_code", "batch_cohort", "entry_type", "grade_raw"]).size().reset_index(name="students")


def run(write: bool = True) -> Dict[str, object]:
    st, cr = _load()
    sem = sgpa_by_semester(st)
    avg = mean_sgpa_3_to_6(st)
    cf = course_failure(cr)
    prog, late = progression(st, cr)
    bridge = bridge_courses(cr)
    counts = st[(st["registration_timing"] == "on_schedule") & (st["semester"] == 3)
                & st["batch_cohort"].isin(BATCHES)].groupby(["batch_cohort", "entry_type"])["usn"].nunique().unstack()
    out = {"sgpa_by_semester": sem, "mean_sgpa_3_6": avg, "course_failure": cf, "progression": prog,
           "late_registration": late, "bridge_courses": bridge, "counts": counts.reset_index()}
    if write:
        os.makedirs(OUT_DIR, exist_ok=True)
        for k, v in out.items():
            v.to_csv(os.path.join(OUT_DIR, f"{k}.csv"), index=False)
        out["report"] = write_report(out)
    return out


def write_report(out: Dict[str, object]) -> str:
    from src.ml.reporting import md_table
    r3 = lambda d: d.round(3)
    prog = out["progression"]
    prog_w = prog.pivot_table(index=["batch", "semester"], columns="entry_type", values="rate").reset_index()
    P: List[str] = [
        "# Phase 5B - Regular vs lateral-entry analysis\n",
        "Generated by `python -m src.ml.lateral_analysis`. Descriptive statistics and non-parametric tests; "
        "**differences are associations, not evidence that lateral entry causes them.** Laterals differ in "
        "prior preparation, background and the courses they take, and groups are small.\n",
        "## Students with an on-schedule Sem III row\n", md_table(out["counts"]),
        "## SGPA by semester (on-schedule)\n",
        "Cliff's delta < 0 means laterals tend to have lower SGPA (|d| < 0.15 negligible, < 0.33 small, "
        "< 0.47 medium, otherwise large). `median_diff_by_batch` = lateral minus regular median per batch.\n",
        md_table(r3(out["sgpa_by_semester"]), ["semester", "n_regular", "n_lateral", "median_sgpa_regular",
                                               "median_sgpa_lateral", "cliffs_delta_lateral_vs_regular",
                                               "p_mannwhitney_holm", "median_diff_by_batch"]),
        "## Semester backlog (credits registered > acquired in that semester)\n",
        md_table(r3(out["sgpa_by_semester"]), ["semester", "backlog_rate_regular", "backlog_rate_lateral",
                                               "backlog_odds_ratio", "p_fisher_backlog_holm"]),
        "## Mean SGPA over Sem III-VI (students with all four semesters)\n", md_table(r3(out["mean_sgpa_3_6"])),
        "CGPA is not compared: laterals' CGPA starts at Sem III, regular students' at Sem I.\n",
        "## First-attempt F rate in Sem III/IV core and mathematics courses\n",
        "Only graded first attempts; NE/AB/DX and other codes are excluded. Courses need at least 10 lateral "
        "and 30 regular students.\n",
        md_table(r3(out["course_failure"]), ["course", "semester", "titles", "n_regular", "F_rate_regular",
                                             "n_lateral", "F_rate_lateral", "F_rate_lateral_ci",
                                             "mean_gp_regular", "mean_gp_lateral", "odds_ratio", "p_holm"]),
        "## Progression\n",
        "Share of students with an on-schedule Sem III row who also have an on-schedule row in each later "
        "semester (students who fell behind, left or whose row is missing are not distinguished).\n",
        md_table(r3(prog_w)),
        md_table(r3(out["late_registration"])),
        "## Bridge mathematics (AM31 / AM41)\n",
        "Non-graded courses. They are recorded as `Pass` up to batch 23 and as `PP` from batch 24, which "
        "suggests PP is the newer code for Pass (unverified, so PP stays `unknown` in the dataset).\n",
        md_table(out["bridge_courses"]),
        "## Limitations\n",
        "* 12-21 lateral students per batch; per-course comparisons have wide intervals.\n"
        "* Only results present in the sheets (regular examinations) are used.\n"
        "* Laterals with unusual USN years (e.g. 1MS21CS4xx appearing with batch 21 a year late) are "
        "assigned to batch USN-year - 1 and counted as later-than-schedule.\n",
    ]
    path = os.path.join(OUT_DIR, "lateral_report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(P))
    return path


if __name__ == "__main__":
    o = run()
    print("report:", o["report"])
