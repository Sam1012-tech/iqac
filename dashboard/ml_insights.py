"""
dashboard/ml_insights.py - "ML Insights" section of the IQAC NBA dashboard.

Design rules
------------
* Read-only: shows files produced by `python -m src.ml.train_models all`; it
  never trains models or changes data, so the page is fast and reproducible.
* Every block is labelled by its source:
    ACTUAL RESULTS  - validated results from the result sheets
    OFFICIAL NBA    - figures from the NBA Criterion 4 pipeline (not shown here)
    ML / ANALYSIS   - predictions and statistical analysis
* Aggregates only: no individual student's prediction is displayed.
* Independent of the NBA tabs: app.py calls render() inside a try/except, so a
  missing or broken ML output cannot affect the official NBA pages.
"""

import ast
import json
import os
from typing import Optional

import altair as alt
import pandas as pd
import streamlit as st

BADGES = {
    "actual": ("ACTUAL RESULTS", "#065F46", "#D1FAE5"),
    "nba": ("OFFICIAL NBA", "#1E3A8A", "#DBEAFE"),
    "ml": ("ML PREDICTION", "#92400E", "#FEF3C7"),
    "stats": ("STATISTICAL ANALYSIS", "#5B21B6", "#EDE9FE"),
    "quality": ("DATA QUALITY", "#374151", "#F3F4F6"),
}


def badge(kind: str) -> str:
    text, fg, bg = BADGES[kind]
    return (f'<span style="background:{bg};color:{fg};font-size:0.72rem;font-weight:700;'
            f'padding:2px 8px;border-radius:4px;letter-spacing:0.03em;margin-right:6px">{text}</span>')


def heading(title: str, kind: str, note: Optional[str] = None) -> None:
    st.markdown(f"{badge(kind)} <b style='font-size:1.05rem'>{title}</b>", unsafe_allow_html=True)
    if note:
        st.caption(note)


@st.cache_data(show_spinner=False)
def _csv(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"batch_cohort": str, "batch": str, "cohort": str, "test_cohort": str})


def load(root: str, rel: str) -> Optional[pd.DataFrame]:
    p = os.path.join(root, rel)
    if not os.path.exists(p):
        return None
    return _csv(p, os.path.getmtime(p))


def _missing(rel: str) -> None:
    st.info(f"Output `{rel}` not found. Run `python -m src.ml.train_models all` to generate the ML outputs.")


def _pct(x) -> str:
    return "" if pd.isna(x) else f"{100 * x:.1f}%"


def _ci(s) -> str:
    try:
        lo, hi = ast.literal_eval(s) if isinstance(s, str) else s
        return f"{lo:.2f}-{hi:.2f}"
    except Exception:
        return ""


# --------------------------------------------------------------------------- sections

def section_gateway(root: str) -> None:
    st.markdown("#### Gateway courses (CS31, CS32, CS34): failure risk at the start of Sem III")
    st.markdown(
        "The question: which regular-entry students are at risk of an **F on the first attempt** of a gateway "
        "course, using only Sem I-II results. The model chosen by a pre-declared rule uses **Sem II CGPA "
        "only** - the multi-feature models did not perform measurably better.")
    cut = load(root, "reports/ml/gateway/risk_band_cgpa_cutoffs.csv")
    bands = load(root, "reports/ml/gateway/risk_bands_out_of_fold.csv")
    newest = load(root, "reports/ml/gateway/newest_cohort_band_counts.csv")
    if bands is None:
        return _missing("reports/ml/gateway/risk_bands_out_of_fold.csv")

    c1, c2 = st.columns([3, 2])
    with c1:
        heading("Do the risk bands work? Tested on past batches", "ml",
                "Each past batch scored by a model that never saw it, then compared with actual first-attempt "
                "results.")
        b = bands.copy()
        if cut is not None:
            b = b.merge(cut[["band", "cgpa_s2_from", "cgpa_s2_to"]], on="band", how="left")
            b["Sem II CGPA range"] = b.apply(lambda r: f"{r.cgpa_s2_from:.2f} - {r.cgpa_s2_to:.2f}", axis=1)
        b["Actual F rate"] = b["observed_rate"].map(_pct)
        b["Share of all F"] = b["share_of_all_F"].map(_pct)
        b["Predicted rate"] = b["mean_predicted"].map(_pct)
        cols = ["band"] + (["Sem II CGPA range"] if cut is not None else []) + [
            "students", "observed_F", "Actual F rate", "Predicted rate", "Share of all F"]
        st.dataframe(b[cols].rename(columns={"band": "Risk band", "students": "Students",
                                             "observed_F": "Actual F"}),
                     hide_index=True, use_container_width=True)
    with c2:
        chart = alt.Chart(bands).mark_bar().encode(
            x=alt.X("band:N", sort=["Low", "Medium", "High"], title="Risk band"),
            y=alt.Y("observed_rate:Q", title="Actual first-attempt F rate", axis=alt.Axis(format="%")),
            color=alt.Color("band:N", scale=alt.Scale(domain=["Low", "Medium", "High"],
                                                      range=["#16A34A", "#F59E0B", "#DC2626"]), legend=None),
            tooltip=["band", "students", "observed_F", alt.Tooltip("observed_rate:Q", format=".1%")],
        ).properties(height=230)
        st.altair_chart(chart, use_container_width=True)

    st.divider()
    heading("Batch that has not yet taken Sem III: aggregated risk bands", "ml",
            "Counts only; individual predictions are not shown. These are estimates from past patterns, "
            "not results.")
    if newest is not None and not newest.empty:
        n = newest.melt(id_vars="batch_cohort", var_name="band", value_name="students")
        n = n[n["band"].isin(["Low", "Medium", "High"])]
        k = st.columns(len(n["batch_cohort"].unique()) * 3)
        i = 0
        for bch, g in n.groupby("batch_cohort"):
            tot = g["students"].sum()
            for bn in ["High", "Medium", "Low"]:
                v = int(g.loc[g["band"] == bn, "students"].sum())
                k[i].metric(f"Batch {bch}: {bn} risk ({100 * v / tot:.0f}% of {tot})", v)
                i += 1
    else:
        st.caption("No batch currently awaiting Sem III.")

    st.divider()
    heading("Actual first-attempt F rate by Sem II CGPA", "actual",
            "Validated results, regular entrants, batches 21-24. This is what the model learns from.")
    d = load(root, "reports/ml/gateway/F_rate_by_cgpa_band.csv")
    if d is not None:
        chart = alt.Chart(d).mark_bar().encode(
            x=alt.X("cgpa_s2_band:N", sort=["<6", "6-7", "7-8", "8-9", ">=9"], title="Sem II CGPA"),
            xOffset="base_code:N",
            y=alt.Y("F_rate:Q", title="F rate (first attempt)", axis=alt.Axis(format="%")),
            color=alt.Color("base_code:N", title="Course"),
            tooltip=["base_code", "cgpa_s2_band", "students", "F", alt.Tooltip("F_rate:Q", format=".1%")],
        ).properties(height=260)
        st.altair_chart(chart, use_container_width=True)
    st.caption("CS31 and CS32 have too few failures for a reliable course-specific model (CS31 had none in "
               "batch 22); they are shown descriptively and are covered by the combined 'any gateway F' model.")


def section_cgpa(root: str) -> None:
    st.markdown("#### Academic performance forecast: final CGPA")
    agg = load(root, "reports/ml/cgpa/current_batches_forecast_aggregate.csv")
    sel = load(root, "reports/ml/cgpa/model_selection.csv")
    if agg is None:
        return _missing("reports/ml/cgpa/current_batches_forecast_aggregate.csv")
    heading("Forecast distribution of final CGPA for batches still in progress", "ml",
            "Each batch is forecast from its latest completed checkpoint. The +/- band is an 80% interval "
            "estimated on past batches. Final CGPA history exists for only two batches (21, 22).")
    bands = ["<6", "6-7", "7-8", "8-9", ">=9"]
    long = agg.melt(id_vars=["batch_cohort", "checkpoint", "model", "students", "mean_predicted",
                             "interval_halfwidth"], value_vars=bands, var_name="band", value_name="n")
    long["label"] = ("Batch " + long["batch_cohort"] + " (from Sem " + long["checkpoint"].astype(str) + ", +/-"
                     + long["interval_halfwidth"].round(2).astype(str) + ")")
    chart = alt.Chart(long).mark_bar().encode(
        y=alt.Y("label:N", title=None, axis=alt.Axis(labelLimit=360)),
        x=alt.X("n:Q", stack="normalize", title="Share of students", axis=alt.Axis(format="%")),
        color=alt.Color("band:N", sort=bands, title="Forecast final CGPA",
                        scale=alt.Scale(domain=bands, range=["#DC2626", "#F97316", "#FACC15", "#4ADE80", "#15803D"])),
        order=alt.Order("band_order:Q"),
        tooltip=["label", "band", "n"],
    ).transform_calculate(band_order=f"indexof({json.dumps(bands)}, datum.band)").properties(height=150)
    st.altair_chart(chart, use_container_width=True)
    st.dataframe(agg.rename(columns={"batch_cohort": "Batch", "checkpoint": "From Sem", "model": "Model",
                                     "students": "Students", "mean_predicted": "Mean forecast",
                                     "interval_halfwidth": "80% interval +/-"}).round(2),
                 hide_index=True, use_container_width=True)
    if sel is not None:
        with st.expander("How accurate are these forecasts? (tested on past batches)"):
            heading("Model selection per checkpoint", "ml")
            s = sel.copy()
            s["MAE gain vs carry-forward (95% CI)"] = s.apply(
                lambda r: f"{r.mae_diff_ridge_minus_carry:+.3f} ({r.ci_low:+.3f} to {r.ci_high:+.3f})", axis=1)
            st.dataframe(s[["setting", "n", "cohorts", "MAE gain vs carry-forward (95% CI)", "selected", "reason"]],
                         hide_index=True, use_container_width=True)
            st.caption("'carry_forward' assumes CGPA stays as it is; ridge is used only where it is clearly better.")


def section_lateral(root: str) -> None:
    st.markdown("#### Regular vs lateral-entry students")
    st.warning("These are group comparisons. They describe differences; they do **not** show that lateral entry "
               "causes them. Laterals differ in background and courses, and there are only 12-21 per batch.")
    sem = load(root, "reports/ml/lateral/sgpa_by_semester.csv")
    cf = load(root, "reports/ml/lateral/course_failure.csv")
    prog = load(root, "reports/ml/lateral/progression.csv")
    if sem is None:
        return _missing("reports/ml/lateral/sgpa_by_semester.csv")
    heading("SGPA by semester (median, on-schedule students, batches 21-24)", "stats")
    long = sem.melt(id_vars="semester", value_vars=["median_sgpa_regular", "median_sgpa_lateral"],
                    var_name="group", value_name="median_sgpa")
    long["group"] = long["group"].map({"median_sgpa_regular": "Regular", "median_sgpa_lateral": "Lateral"})
    chart = alt.Chart(long).mark_line(point=True).encode(
        x=alt.X("semester:O", title="Semester"), y=alt.Y("median_sgpa:Q", title="Median SGPA",
                                                          scale=alt.Scale(zero=False)),
        color=alt.Color("group:N", title=None), tooltip=["semester", "group", "median_sgpa"],
    ).properties(height=240)
    st.altair_chart(chart, use_container_width=True)
    t = sem[["semester", "n_regular", "n_lateral", "cliffs_delta_lateral_vs_regular", "p_mannwhitney_holm",
             "median_diff_by_batch", "backlog_rate_regular", "backlog_rate_lateral"]].copy()
    t["backlog_rate_regular"] = t["backlog_rate_regular"].map(_pct)
    t["backlog_rate_lateral"] = t["backlog_rate_lateral"].map(_pct)
    st.dataframe(t.round(3).rename(columns={"cliffs_delta_lateral_vs_regular": "Effect size (Cliff's d)",
                                            "p_mannwhitney_holm": "p (Holm)",
                                            "median_diff_by_batch": "Lateral - regular median, by batch"}),
                 hide_index=True, use_container_width=True)
    st.caption("Cliff's d < 0: laterals tend to score lower. |d| < 0.15 negligible, < 0.33 small, < 0.47 medium.")

    if cf is not None:
        heading("First-attempt F rate in Sem III/IV core courses", "stats")
        c = cf[["course", "semester", "titles", "n_regular", "F_rate_regular", "n_lateral", "F_rate_lateral",
                "F_rate_lateral_ci", "p_holm"]].copy()
        for col in ("F_rate_regular", "F_rate_lateral"):
            c[col] = c[col].map(_pct)
        st.dataframe(c.round(3), hide_index=True, use_container_width=True)
    if prog is not None:
        heading("Still on schedule in later semesters (share of students who started Sem III)", "stats")
        pw = prog.pivot_table(index=["batch", "semester"], columns="entry_type", values="rate").reset_index()
        st.dataframe(pw.round(3), hide_index=True, use_container_width=True)


def section_drift(root: str) -> None:
    st.markdown("#### Course-wise and batch-wise grade trends")
    st.warning("A flag means grades differed between batches. It is **not** evidence that the examination became "
               "easier or harder - intake, teaching, assessment, grading practice and recording codes all matter.")
    summ = load(root, "reports/ml/drift/summary.csv")
    pb = load(root, "reports/ml/drift/per_batch.csv")
    ch = load(root, "reports/ml/drift/curriculum_changes.csv")
    codes = load(root, "reports/ml/drift/recording_codes_by_batch.csv")
    if summ is None or pb is None:
        return _missing("reports/ml/drift/summary.csv")

    flagged = summ[summ["flag_for_review"]]
    st.metric("Courses flagged for faculty/IQAC review", f"{len(flagged)} of {len(summ)} compared")
    groups = summ.sort_values(["flag_for_review", "cramers_v"], ascending=[False, False])
    labels = {r.course_group: f"{'[flag] ' if r.flag_for_review else ''}{r.course_group.split('#')[0]} - {r.title} "
                              f"(Sem {r.semester})" for r in groups.itertuples()}
    choice = st.selectbox("Course", list(labels), format_func=lambda g: labels[g], key="ml_drift_course")
    g = pb[(pb["course_group"] == choice) & pb["compared"]]
    heading("Grade distribution by batch (first attempts)", "actual",
            "Validated results. Comparisons use batches with at least 30 graded first attempts.")
    bins = ["O", "A+", "A", "B+", "B", "C/P", "F"]
    long = g.melt(id_vars=["batch"], value_vars=[f"share_{b}" for b in bins], var_name="grade", value_name="share")
    long["grade"] = long["grade"].str.replace("share_", "", regex=False)
    chart = alt.Chart(long).mark_bar().encode(
        y=alt.Y("batch:N", title="Batch"),
        x=alt.X("share:Q", stack="normalize", title="Share of graded students", axis=alt.Axis(format="%")),
        color=alt.Color("grade:N", sort=bins, scale=alt.Scale(
            domain=bins, range=["#14532D", "#16A34A", "#4ADE80", "#A3E635", "#FACC15", "#F97316", "#DC2626"])),
        order=alt.Order("gorder:Q"),
        tooltip=["batch", "grade", alt.Tooltip("share:Q", format=".1%")],
    ).transform_calculate(gorder=f"indexof({json.dumps(bins)}, datum.grade)").properties(height=60 + 30 * len(g))
    st.altair_chart(chart, use_container_width=True)
    row = summ[summ["course_group"] == choice].iloc[0]
    heading("Test result", "stats")
    pv = "< 0.0001" if row.p_chi2_holm < 1e-4 else f"= {row.p_chi2_holm:.4f}"
    st.write(f"Cramer's V = {row.cramers_v:.3f}, Holm-adjusted p {pv}. "
             f"F rate ranges from {_pct(row.F_rate_min)} to {_pct(row.F_rate_max)}."
             + (f" Batch(es) with an unusual F rate: {row.F_rate_outlier_batches}."
                if isinstance(row.F_rate_outlier_batches, str) and row.F_rate_outlier_batches else ""))
    with st.expander("All flagged courses"):
        st.dataframe(flagged[["course_group", "title", "semester", "batches", "n_graded", "F_rate_min", "F_rate_max",
                              "cramers_v", "p_chi2_holm", "F_rate_outlier_batches"]].round(3),
                     hide_index=True, use_container_width=True)
    if ch is not None:
        with st.expander(f"Curriculum changes: same code, different course ({ch['base_code'].nunique()} codes)"):
            st.dataframe(ch[["base_code", "title", "batches", "students"]], hide_index=True, use_container_width=True)
    if codes is not None:
        with st.expander("Recording-code changes across batches"):
            st.dataframe(codes, hide_index=True, use_container_width=True)
            st.caption("NE stops and DX starts at batch 24; Pass stops and PP starts at batch 24. DX and PP remain "
                       "'unknown' until their meaning is confirmed by the examination section.")


def section_evaluation(root: str) -> None:
    st.markdown("#### Model evaluation")
    st.markdown("Every model is tested on **whole batches it never saw**: forward chaining (train on earlier "
                "batches, test on the next) and leave-one-batch-out. Each is compared with a simple baseline. "
                "Accuracy is not shown - with ~10% failures, predicting 'pass' for everyone would score ~90%.")
    pooled = load(root, "reports/ml/gateway/metrics_pooled_loco.csv")
    folds = load(root, "reports/ml/gateway/metrics_by_fold.csv")
    calib = load(root, "reports/ml/gateway/calibration_out_of_fold.csv")
    if pooled is None:
        return _missing("reports/ml/gateway/metrics_pooled_loco.csv")
    heading("Gateway failure risk: pooled across batches", "ml")
    p = pooled.copy()
    p["ROC-AUC (95% CI)"] = p["roc_auc"].round(3).astype(str) + " (" + p["roc_auc_ci"].map(_ci) + ")"
    p["PR-AUC (95% CI)"] = p["pr_auc"].round(3).astype(str) + " (" + p["pr_auc_ci"].map(_ci) + ")"
    st.dataframe(p[["target", "model", "n", "positives", "prevalence", "ROC-AUC (95% CI)", "PR-AUC (95% CI)",
                    "brier_skill", "calibration_slope", "recall_top20", "precision_top20"]].round(3),
                 hide_index=True, use_container_width=True)
    st.caption("PR-AUC should be compared with the prevalence (the value a no-skill model gets). "
               "Targets: any_F = F in any gateway course; any_nonpass = F/NE/AB; CS34_F = CS34 only.")
    if folds is not None:
        heading("Forward chaining: each new batch predicted from earlier batches only", "ml")
        fc = folds[(folds["scheme"] == "forward_chaining") & (folds["target"] == "any_F")]
        chart = alt.Chart(fc).mark_line(point=True).encode(
            x=alt.X("test_cohort:N", title="Test batch"), y=alt.Y("pr_auc:Q", title="PR-AUC"),
            color=alt.Color("model:N"), tooltip=["model", "test_cohort", "train_cohorts", "positives",
                                                 alt.Tooltip("pr_auc:Q", format=".3f"),
                                                 alt.Tooltip("roc_auc:Q", format=".3f")],
        ).properties(height=220)
        st.altair_chart(chart, use_container_width=True)
    if calib is not None:
        heading("Calibration: predicted vs actual F rate (out-of-fold)", "ml")
        base = alt.Chart(calib).encode(x=alt.X("mean_predicted:Q", title="Mean predicted", scale=alt.Scale(domain=[0, 1])),
                                       y=alt.Y("observed_rate:Q", title="Actual rate", scale=alt.Scale(domain=[0, 1])))
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color="#9CA3AF").encode(x="x", y="y")
        st.altair_chart((diag + base.mark_circle(size=90).encode(tooltip=["bin", "n", "positives"])).properties(height=240),
                        use_container_width=True)
    cg = load(root, "reports/ml/cgpa/metrics_pooled_loco.csv")
    if cg is not None:
        heading("CGPA forecasts: error on held-out batches", "ml")
        st.dataframe(cg[["target", "checkpoint", "model", "n", "mae", "rmse", "r2", "fc_mean_mae"]].round(3),
                     hide_index=True, use_container_width=True)
    with st.expander("Limitations"):
        st.markdown(
            "* About 60-70 gateway failures in total; confidence intervals are wide.\n"
            "* Only regular examinations are in the source sheets (no supplementary results).\n"
            "* DX, PP and other unverified codes are not counted as pass or fail.\n"
            "* Final-CGPA history exists for two batches only.\n"
            "* Course content changed across schemes; predictions reflect past patterns and must not be used "
            "for decisions about individual students without academic review.")


def section_quality(root: str) -> None:
    st.markdown("#### Dataset quality and extraction")
    man_p = os.path.join(root, "ml_data", "dataset_manifest.json")
    if not os.path.exists(man_p):
        return _missing("ml_data/dataset_manifest.json")
    with open(man_p, encoding="utf-8") as f:
        man = json.load(f)
    heading("Extraction summary", "quality",
            "Course grades were accepted only where they reproduce the sheet's own credit and grade-point totals.")
    k = st.columns(5)
    k[0].metric(f"Source files ({man['files_duplicate_copies']} duplicate copies)", man["files_total"])
    k[1].metric("Validated course records", f"{man['course_rows_validated']:,}")
    k[2].metric("Quarantined course records", f"{man['course_rows_quarantined']:,}")
    k[3].metric(f"Student-terms validated (of {man['student_terms']:,})", f"{man['student_terms_validated']:,}")
    k[4].metric("Students in dataset", f"{man['unique_students_validated']:,}")

    bf = load(root, "reports/ml/by_file.csv")
    if bf is not None:
        heading("Validation by source file", "quality")
        b = bf[["source_file", "mode", "semester", "academic_year", "student_terms", "validated", "quarantined",
                "summary_only", "file_layout_unreliable"]].copy()
        b["validated %"] = (100 * b["validated"] / (b["validated"] + b["quarantined"])).round(1)
        st.dataframe(b, hide_index=True, use_container_width=True)
    reasons = man.get("quarantine_reason_counts", {})
    if reasons:
        heading("Why student-terms were quarantined", "quality")
        r = pd.DataFrame(list(reasons.items()), columns=["reason", "student_terms"])
        st.altair_chart(alt.Chart(r).mark_bar(color="#6B7280").encode(
            x=alt.X("student_terms:Q", title="Student-terms"), y=alt.Y("reason:N", sort="-x", title=None),
            tooltip=["reason", "student_terms"]).properties(height=200), use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        d = load(root, "reports/ml/duplicates.csv")
        if d is not None:
            heading("Duplicate files (by SHA-256)", "quality")
            st.dataframe(d[["path", "is_canonical", "dominant_student_batch_in_file"]], hide_index=True,
                         use_container_width=True)
    with c2:
        u = load(root, "reports/ml/unknown_grades.csv")
        if u is not None:
            heading("Unverified grade codes (kept as 'unknown')", "quality")
            st.dataframe(u[["grade_code", "occurrences", "students", "cohorts_of_students",
                            "evidence_behaves_as_acquired", "evidence_behaves_as_not_acquired"]],
                         hide_index=True, use_container_width=True)
    x = load(root, "reports/ml/consolidated_crosscheck.csv")
    if x is not None:
        with st.expander("Cross-check of summary rows against the department workbook"):
            st.dataframe(x, hide_index=True, use_container_width=True)


# --------------------------------------------------------------------------- entry point

def render(root: str) -> None:
    st.subheader("ML Insights")
    st.markdown(
        f"{badge('actual')} validated results from the sheets &nbsp; {badge('nba')} official Criterion 4 figures "
        f"(other tabs) &nbsp; {badge('ml')} model estimates &nbsp; {badge('stats')} statistical comparisons",
        unsafe_allow_html=True)
    st.info("ML predictions and analyses support planning and review. They **never replace actual student results "
            "or the official NBA calculations**, which are produced separately and are unaffected by this section. "
            "Only aggregated figures are shown.")
    if not os.path.exists(os.path.join(root, "ml_data", "dataset_manifest.json")):
        st.warning("ML outputs have not been generated yet. Run:\n\n`python -m src.ml.train_models all`")
        return
    tabs = st.tabs(["Gateway risk", "Performance forecast", "Regular vs lateral", "Grade trends",
                    "Model evaluation", "Data quality"])
    for tab, fn in zip(tabs, (section_gateway, section_cgpa, section_lateral, section_drift,
                              section_evaluation, section_quality)):
        with tab:
            try:
                fn(root)
            except Exception as e:  # keep one broken section from hiding the others
                st.error(f"This section could not be displayed: {e}")
