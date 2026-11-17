"""
gateway_predictor.py - Phase 4: gateway-course failure-risk models.

Targets (see features.py)
  primary    : any_F      - F on first attempt in >=1 of CS31/CS32/CS34 (student level)
  sensitivity: any_nonpass- F/NE/AB on first attempt in >=1 gateway course
  secondary  : CS32_F, CS34_F - per course
  CS31 alone : descriptive only when it has fewer than MIN_EVENTS_TO_MODEL events
               or a cohort with zero events (it has both).

Candidate models: prevalence (no skill), cgpa_only (1-feature logistic),
logreg (L2 logistic, all features), gboost (shallow histogram gradient boosting).

Pre-declared selection rule
  The simplest adequate model wins. A more complex model replaces a simpler one
  only if (a) its pooled leave-one-cohort-out PR-AUC is higher with a paired
  bootstrap 95% CI that excludes 0, and (b) its mean forward-chaining PR-AUC is
  not lower. If no model clears (a) against cgpa_only, the report says the
  multivariable model does not demonstrably add value over Sem II CGPA.

Outputs: reports/ml/gateway/*, ml_data/features/*, ml_data/predictions/*, models/*
Student-level predictions are internal files; the dashboard shows aggregates.
"""

import json
import os
from datetime import datetime
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.ml import config
from src.ml.evaluation import (binary_metrics, bootstrap_ci, calibration_table, forward_chaining,
                               leave_one_cohort_out, paired_bootstrap_diff)
from src.ml.features import FEATURE_SPEC, FEATURES, build_gateway_tables
from src.ml.preprocessing import features_for, make_pipeline
from sklearn.metrics import average_precision_score

MIN_EVENTS_TO_MODEL = 40          # total positives required to fit a model for a target
MIN_TEST_EVENTS_RELIABLE = 5      # fold metrics with fewer positives are flagged unreliable
CANDIDATES = ["prevalence", "cgpa_only", "logreg", "gboost"]
COMPLEXITY_ORDER = ["cgpa_only", "logreg", "gboost"]
RISK_BANDS = [(0.0, 0.05, "Low"), (0.05, 0.20, "Medium"), (0.20, 1.0001, "High")]

OUT_DIR = os.path.join(config.ML_REPORTS_DIR, "gateway")
FEAT_DIR = os.path.join(config.ML_DATA_DIR, "features")
PRED_DIR = os.path.join(config.ML_DATA_DIR, "predictions")
MODEL_DIR = os.path.join(config.PROJECT_ROOT, "models")


def band_of(p: np.ndarray) -> np.ndarray:
    out = np.empty(len(p), dtype=object)
    for lo, hi, name in RISK_BANDS:
        out[(p >= lo) & (p < hi)] = name
    return out


# --------------------------------------------------------------------------- data

def load_tables():
    cr = pd.read_csv(os.path.join(config.ML_DATA_DIR, "course_records.csv"), low_memory=False)
    st = pd.read_csv(os.path.join(config.ML_DATA_DIR, "student_terms.csv"))
    return build_gateway_tables(cr, st)


def target_frames(stu: pd.DataFrame, course: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Model-ready rows (labelled, no feature exclusion) for every target."""
    ok_s = stu[(stu["feature_exclusion"] == "")]
    frames = {
        "any_F": ok_s[ok_s["label_any_F"].notna()].assign(y=lambda d: d["label_any_F"].astype(int)),
        "any_nonpass": ok_s[ok_s["label_any_nonpass"].notna()].assign(y=lambda d: d["label_any_nonpass"].astype(int)),
    }
    ok_c = course[course["feature_exclusion"] == ""]
    for code in ["CS31", "CS32", "CS34"]:
        d = ok_c[(ok_c["base_code"] == code) & ok_c["label_F"].notna()]
        frames[f"{code}_F"] = d.assign(y=d["label_F"].astype(int))
    return frames


def modelling_decision(d: pd.DataFrame) -> Dict[str, object]:
    per_cohort = d.groupby("batch_cohort")["y"].sum()
    events = int(d["y"].sum())
    reasons = []
    if events < MIN_EVENTS_TO_MODEL:
        reasons.append(f"only {events} events (< {MIN_EVENTS_TO_MODEL})")
    zero = per_cohort[per_cohort == 0].index.tolist()
    if zero:
        reasons.append(f"zero events in cohort(s) {', '.join(zero)}")
    return {"events": events, "rows": int(len(d)), "events_by_cohort": per_cohort.to_dict(),
            "model": not reasons, "reason": "; ".join(reasons) or "sufficient data"}


# --------------------------------------------------------------------------- experiments

def run_scheme(d: pd.DataFrame, kind: str, scheme: str) -> pd.DataFrame:
    folds = forward_chaining if scheme == "forward_chaining" else leave_one_cohort_out
    feats = features_for(kind, FEATURES)
    out = []
    for train_c, test_c in folds(sorted(d["batch_cohort"].unique())):
        tr = d[d["batch_cohort"].isin(train_c)]
        te = d[d["batch_cohort"] == test_c]
        if tr["y"].nunique() < 2 or te.empty:
            continue
        pipe = make_pipeline(kind, feats).fit(tr[feats], tr["y"])
        p = pipe.predict_proba(te[feats])[:, 1]
        out.append(pd.DataFrame({"usn": te["usn"].values, "batch_cohort": test_c, "y": te["y"].values,
                                 "p": p, "model": kind, "scheme": scheme,
                                 "train_cohorts": ",".join(train_c), "train_prevalence": tr["y"].mean()}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def evaluate_target(name: str, d: pd.DataFrame) -> Dict[str, object]:
    preds = pd.concat([run_scheme(d, k, s) for k in CANDIDATES
                       for s in ("forward_chaining", "leave_one_cohort_out")], ignore_index=True)
    fold_rows = []
    for (k, s, c), g in preds.groupby(["model", "scheme", "batch_cohort"]):
        m = binary_metrics(g["y"], g["p"], g["train_prevalence"].iloc[0])
        m.update({"target": name, "model": k, "scheme": s, "test_cohort": c,
                  "train_cohorts": g["train_cohorts"].iloc[0],
                  "reliable": m["positives"] >= MIN_TEST_EVENTS_RELIABLE})
        fold_rows.append(m)
    folds = pd.DataFrame(fold_rows)

    loco = preds[preds["scheme"] == "leave_one_cohort_out"]
    pooled_rows = []
    pr = lambda y, p: average_precision_score(y, p)
    for k, g in loco.groupby("model"):
        m = binary_metrics(g["y"], g["p"], float(d["y"].mean()))
        m["pr_auc_ci"] = bootstrap_ci(g["y"], g["p"], pr, seed=1)
        from sklearn.metrics import roc_auc_score
        m["roc_auc_ci"] = bootstrap_ci(g["y"], g["p"], roc_auc_score, seed=2)
        m.update({"target": name, "model": k})
        fc = folds[(folds["model"] == k) & (folds["scheme"] == "forward_chaining")]
        m["fc_mean_pr_auc"] = float(fc["pr_auc"].mean())
        m["fc_mean_roc_auc"] = float(fc["roc_auc"].mean())
        pooled_rows.append(m)
    pooled = pd.DataFrame(pooled_rows)

    # pairwise comparisons on identical students (LOCO out-of-fold)
    wide = loco.pivot_table(index="usn", columns="model", values="p")
    ys = loco.drop_duplicates("usn").set_index("usn")["y"].reindex(wide.index)
    comps = []
    for a, b in [("logreg", "cgpa_only"), ("gboost", "logreg"), ("gboost", "cgpa_only"), ("cgpa_only", "prevalence")]:
        if a in wide and b in wide:
            pt, lo, hi = paired_bootstrap_diff(ys, wide[a], wide[b], pr, seed=3)
            comps.append({"target": name, "comparison": f"{a} - {b}", "metric": "PR-AUC (LOCO pooled)",
                          "difference": pt, "ci_low": lo, "ci_high": hi, "ci_excludes_0": lo > 0 or hi < 0})
    comps = pd.DataFrame(comps)

    # pre-declared selection
    sel, why = "cgpa_only", ["start from simplest model (cgpa_only)"]
    pooled_i = pooled.set_index("model")
    for cand in ["logreg", "gboost"]:
        row = comps[comps["comparison"] == f"{cand} - {sel}"]
        better = bool(len(row)) and bool(row["ci_low"].iloc[0] > 0)
        fc_ok = pooled_i.loc[cand, "fc_mean_pr_auc"] >= pooled_i.loc[sel, "fc_mean_pr_auc"]
        if better and fc_ok:
            why.append(f"{cand} adopted: PR-AUC gain over {sel} CI excludes 0 and forward-chaining not worse")
            sel = cand
        else:
            why.append(f"{cand} not adopted over {sel}: "
                       + ("PR-AUC gain CI includes 0" if not better else "forward-chaining PR-AUC lower"))
    return {"preds": preds, "folds": folds, "pooled": pooled, "comparisons": comps,
            "selected": sel, "selection_reasoning": why}


# --------------------------------------------------------------------------- explanation & bands

def explain(d: pd.DataFrame, name: str) -> Dict[str, pd.DataFrame]:
    feats = features_for("logreg", FEATURES)
    pipe = make_pipeline("logreg", feats).fit(d[feats], d["y"])
    names = list(pipe.named_steps["impute"].get_feature_names_out(feats))
    coef = pipe.named_steps["model"].coef_[0]
    coefs = pd.DataFrame({"target": name, "feature": names, "coef_per_sd": coef,
                          "odds_ratio_per_sd": np.exp(coef)})
    coefs["description"] = coefs["feature"].map(lambda f: FEATURE_SPEC.get(f, "was-missing indicator for " + f.replace("missingindicator_", "")))
    coefs = coefs.reindex(coefs["coef_per_sd"].abs().sort_values(ascending=False).index)

    rows = []
    for train_c, test_c in leave_one_cohort_out(sorted(d["batch_cohort"].unique())):
        tr, te = d[d["batch_cohort"].isin(train_c)], d[d["batch_cohort"] == test_c]
        if te["y"].nunique() < 2:
            continue
        p = make_pipeline("logreg", feats).fit(tr[feats], tr["y"])
        r = permutation_importance(p, te[feats], te["y"], scoring="average_precision", n_repeats=30, random_state=0)
        for f, m in zip(feats, r.importances_mean):
            rows.append({"target": name, "feature": f, "test_cohort": test_c, "pr_auc_drop": m})
    perm = pd.DataFrame(rows).groupby(["target", "feature"])["pr_auc_drop"].agg(["mean", "min", "max"]).reset_index()
    perm = perm.sort_values("mean", ascending=False)
    return {"coefficients": coefs, "permutation_importance": perm}


def band_table(y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    b = band_of(p)
    rows = []
    for _, _, name in RISK_BANDS:
        m = b == name
        rows.append({"band": name, "students": int(m.sum()), "observed_F": int(y[m].sum()),
                     "observed_rate": float(y[m].mean()) if m.any() else np.nan,
                     "mean_predicted": float(p[m].mean()) if m.any() else np.nan,
                     "share_of_all_F": float(y[m].sum() / y.sum()) if y.sum() else np.nan})
    return pd.DataFrame(rows)


def descriptive_by_cgpa(course: pd.DataFrame) -> pd.DataFrame:
    d = course[(course["feature_exclusion"] == "") & course["label_F"].notna()].copy()
    d["cgpa_s2_band"] = pd.cut(d["cgpa_s2"], [0, 6, 7, 8, 9, 10.01], right=False,
                               labels=["<6", "6-7", "7-8", "8-9", ">=9"])
    g = d.groupby(["base_code", "cgpa_s2_band"], observed=False)["label_F"].agg(["size", "sum", "mean"]).reset_index()
    return g.rename(columns={"size": "students", "sum": "F", "mean": "F_rate"})


# --------------------------------------------------------------------------- main

def run(write: bool = True) -> Dict[str, object]:
    stu, course = load_tables()
    frames = target_frames(stu, course)

    decisions, results = {}, {}
    for name, d in frames.items():
        dec = modelling_decision(d)
        decisions[name] = dec
        if dec["model"]:
            results[name] = evaluate_target(name, d)

    # exclusion audit: are excluded students different?
    lab = stu[stu["label_any_F"].notna()]
    excl_audit = pd.DataFrame([
        {"group": "included", "students": int((lab["feature_exclusion"] == "").sum()),
         "any_F_rate": float(lab.loc[lab["feature_exclusion"] == "", "label_any_F"].mean())},
        {"group": "excluded (missing Sem I/II record)", "students": int((lab["feature_exclusion"] != "").sum()),
         "any_F_rate": float(lab.loc[lab["feature_exclusion"] != "", "label_any_F"].mean())},
    ])

    primary = "any_F"
    res = results[primary]
    sel = res["selected"]
    d = frames[primary]
    loco_sel = res["preds"][(res["preds"]["scheme"] == "leave_one_cohort_out") & (res["preds"]["model"] == sel)]
    bands_oof = band_table(loco_sel["y"].values, loco_sel["p"].values)
    calib = pd.DataFrame(calibration_table(loco_sel["y"].values, loco_sel["p"].values, [0, 0.05, 0.1, 0.2, 0.4, 1.0]))
    expl = {k: explain(frames[k], k) for k in results}

    # final model on all labelled cohorts; score the newest cohort (no Sem III results yet)
    feats = features_for(sel, FEATURES)
    final = make_pipeline(sel, feats).fit(d[feats], d["y"])
    final_lr = make_pipeline("logreg", FEATURES).fit(d[FEATURES], d["y"])
    # Score only batches that have not reached Sem III yet (no batch member has a
    # Sem III outcome). Students of earlier batches without a Sem III attempt
    # (left, detained, delayed) are not a prediction target.
    labelled_batches = set(stu.loc[stu["has_sem3_outcome"], "batch_cohort"])
    unl = stu[(stu["feature_exclusion"] == "") & ~stu["batch_cohort"].isin(labelled_batches)].copy()
    unl["p_selected"] = final.predict_proba(unl[feats])[:, 1]
    unl["p_logreg"] = final_lr.predict_proba(unl[FEATURES])[:, 1]
    unl["band"] = band_of(unl["p_selected"].values)
    newest_bands = unl.groupby(["batch_cohort", "band"]).size().unstack(fill_value=0).reset_index()

    # feature drift of the newest cohort vs training cohorts
    drift = pd.DataFrame([{"feature": f, "train_mean": d[f].mean(), "newest_mean": unl[f].mean(),
                           "train_missing_pct": 100 * d[f].isna().mean(),
                           "newest_missing_pct": 100 * unl[f].isna().mean()} for f in FEATURES])

    # Express band boundaries in CGPA terms when the selected model uses CGPA only.
    cgpa_cutoffs = pd.DataFrame()
    if sel == "cgpa_only":
        grid = pd.DataFrame({"cgpa_s2": np.round(np.arange(0, 10.001, 0.01), 2)})
        pg = final.predict_proba(grid[["cgpa_s2"]])[:, 1]
        rows = []
        for lo, hi, name in RISK_BANDS:
            m = (pg >= lo) & (pg < hi)
            if m.any():
                rows.append({"band": name, "p_from": lo, "p_to": min(hi, 1.0),
                             "cgpa_s2_from": float(grid["cgpa_s2"][m].min()),
                             "cgpa_s2_to": float(grid["cgpa_s2"][m].max())})
        cgpa_cutoffs = pd.DataFrame(rows)

    out = {"student_table": stu, "course_table": course, "decisions": decisions, "results": results,
           "cgpa_cutoffs": cgpa_cutoffs,
           "selected": sel, "exclusion_audit": excl_audit, "bands_oof": bands_oof, "calibration": calib,
           "explanations": expl, "newest_scores": unl, "newest_bands": newest_bands, "drift": drift,
           "descriptive": descriptive_by_cgpa(course), "final_model": final, "final_logreg": final_lr}
    if write:
        _write(out)
    return out


def _write(out: Dict[str, object]) -> None:
    for d in (OUT_DIR, FEAT_DIR, PRED_DIR, MODEL_DIR):
        os.makedirs(d, exist_ok=True)
    out["student_table"].to_csv(os.path.join(FEAT_DIR, "gateway_student_features.csv"), index=False)
    out["course_table"].to_csv(os.path.join(FEAT_DIR, "gateway_course_table.csv"), index=False)

    folds = pd.concat([r["folds"] for r in out["results"].values()], ignore_index=True)
    pooled = pd.concat([r["pooled"] for r in out["results"].values()], ignore_index=True)
    comps = pd.concat([r["comparisons"] for r in out["results"].values()], ignore_index=True)
    folds.to_csv(os.path.join(OUT_DIR, "metrics_by_fold.csv"), index=False)
    pooled.to_csv(os.path.join(OUT_DIR, "metrics_pooled_loco.csv"), index=False)
    comps.to_csv(os.path.join(OUT_DIR, "model_comparisons.csv"), index=False)
    pd.concat([e["coefficients"] for e in out["explanations"].values()]).to_csv(
        os.path.join(OUT_DIR, "logreg_coefficients.csv"), index=False)
    pd.concat([e["permutation_importance"] for e in out["explanations"].values()]).to_csv(
        os.path.join(OUT_DIR, "permutation_importance.csv"), index=False)
    out["bands_oof"].to_csv(os.path.join(OUT_DIR, "risk_bands_out_of_fold.csv"), index=False)
    out["calibration"].to_csv(os.path.join(OUT_DIR, "calibration_out_of_fold.csv"), index=False)
    out["newest_bands"].to_csv(os.path.join(OUT_DIR, "newest_cohort_band_counts.csv"), index=False)
    out["drift"].to_csv(os.path.join(OUT_DIR, "newest_cohort_feature_drift.csv"), index=False)
    out["descriptive"].to_csv(os.path.join(OUT_DIR, "F_rate_by_cgpa_band.csv"), index=False)
    out["exclusion_audit"].to_csv(os.path.join(OUT_DIR, "exclusion_audit.csv"), index=False)
    out["cgpa_cutoffs"].to_csv(os.path.join(OUT_DIR, "risk_band_cgpa_cutoffs.csv"), index=False)

    preds = pd.concat([r["preds"].assign(target=k) for k, r in out["results"].items()], ignore_index=True)
    preds.to_csv(os.path.join(PRED_DIR, "gateway_out_of_fold_predictions.csv"), index=False)
    out["newest_scores"][["usn", "batch_cohort", "p_selected", "p_logreg", "band"]].to_csv(
        os.path.join(PRED_DIR, "gateway_newest_cohort_scores.csv"), index=False)

    joblib.dump(out["final_model"], os.path.join(MODEL_DIR, "gateway_any_F_selected.joblib"))
    joblib.dump(out["final_logreg"], os.path.join(MODEL_DIR, "gateway_any_F_logreg.joblib"))
    card = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "target": "F on first attempt in >=1 of CS31/CS32/CS34 (regular entry, on-schedule Sem III)",
        "selected_model": out["selected"],
        "selection_reasoning": out["results"]["any_F"]["selection_reasoning"],
        "features": FEATURES, "feature_definitions": FEATURE_SPEC,
        "training_cohorts": sorted(out["results"]["any_F"]["preds"]["batch_cohort"].unique().tolist()),
        "modelling_decisions": out["decisions"],
        "risk_bands": [{"band": n, "p_from": lo, "p_to": min(hi, 1.0)} for lo, hi, n in RISK_BANDS],
        "intended_use": "Aggregated early-warning for IQAC/faculty planning. Not a substitute for actual "
                        "results or official NBA figures; not for decisions about individual students "
                        "without academic review.",
    }
    with open(os.path.join(MODEL_DIR, "gateway_model_card.json"), "w", encoding="utf-8") as f:
        json.dump(card, f, indent=2, default=str)


def write_report(out: Dict[str, object]) -> str:
    from src.ml.reporting import md_table
    path = os.path.join(OUT_DIR, "gateway_report.md")
    res = out["results"]["any_F"]
    pooled = pd.concat([r["pooled"] for r in out["results"].values()], ignore_index=True)
    for c in ("roc_auc_ci", "pr_auc_ci"):
        pooled[c] = pooled[c].map(lambda t: f"{t[0]:.3f}-{t[1]:.3f}")
    folds = pd.concat([r["folds"] for r in out["results"].values()], ignore_index=True)
    comps = pd.concat([r["comparisons"] for r in out["results"].values()], ignore_index=True)
    dec = pd.DataFrame([{"target": k, **{kk: v[kk] for kk in ("rows", "events", "model", "reason")},
                         "events_by_cohort": ", ".join(f"{c}:{n}" for c, n in v["events_by_cohort"].items())}
                        for k, v in out["decisions"].items()])
    r3 = lambda d: d.round(3)
    P: List[str] = []
    P.append("# Phase 4 - Gateway course failure-risk prediction\n")
    P.append("Generated by `python -m src.ml.gateway_predictor`. All numbers are computed from the validated "
             "Phase 2 dataset. These are analytical estimates, not actual results and not NBA figures.\n")
    P.append("## Setting\n")
    P.append("* **Question:** at the start of Sem III, which regular-entry students are at risk of an F on the "
             "first attempt of CS31, CS32 or CS34?\n"
             "* **Information used:** only Sem I and Sem II results (summary block and validated course rows). "
             "A leakage assertion checks every student's source terms precede their Sem III term.\n"
             "* **Population:** regular entrants of batches 21-24 with an on-schedule Sem III gateway attempt. "
             "Lateral entrants have no Sem I/II record and are not scored.\n"
             "* **Labels:** F = 1, graded pass = 0. NE/AB/DX and other unverified codes are not counted as F; "
             "a sensitivity target treats F/NE/AB as non-pass.\n")
    P.append("## Which targets were modelled\n")
    P.append(f"A target is modelled only with at least {MIN_EVENTS_TO_MODEL} events and at least one event "
             "in every cohort (pre-declared).\n")
    P.append(md_table(dec))
    P.append("## Features (all available before Sem III)\n")
    P.append(md_table(pd.DataFrame(list(FEATURE_SPEC.items()), columns=["feature", "definition"])))
    P.append(md_table(out["exclusion_audit"].round(3)))
    P.append("Students with a missing Sem I/II record are excluded, not imputed. They fail somewhat more "
             "often, so the evaluation slightly under-represents the highest-risk students.\n")
    P.append("## Results - pooled leave-one-cohort-out (one out-of-fold prediction per student)\n")
    P.append(md_table(r3(pooled), ["target", "model", "n", "positives", "prevalence", "roc_auc", "roc_auc_ci",
                                   "pr_auc", "pr_auc_ci", "brier", "brier_skill", "calibration_slope",
                                   "recall_top10", "precision_top10", "recall_top20", "precision_top20"]))
    P.append("PR-AUC must be read against prevalence (its no-skill value). Accuracy is not reported because "
             "predicting 'pass' for everyone would already score about 90%.\n")
    P.append("## Results - forward chaining (train on earlier cohorts, test on the next)\n")
    fc = folds[folds["scheme"] == "forward_chaining"]
    P.append(md_table(r3(fc), ["target", "model", "test_cohort", "train_cohorts", "n", "positives", "reliable",
                               "roc_auc", "pr_auc", "brier_skill", "recall_top20", "mean_predicted",
                               "prevalence"]))
    P.append("## Model comparison (paired bootstrap on the same students)\n")
    P.append(md_table(r3(comps)))
    P.append(f"**Selected model for the primary target: `{out['selected']}`.**\n")
    P.append("\n".join(f"* {w}" for w in res["selection_reasoning"]) + "\n")
    P.append("## Explanation\n")
    P.append("Permutation importance (drop in PR-AUC when a feature is shuffled, logistic model, mean over "
             "test cohorts):\n")
    perm = pd.concat([e["permutation_importance"] for e in out["explanations"].values()])
    P.append(md_table(r3(perm[perm["target"] == "any_F"])))
    P.append("Logistic coefficients (per standard deviation). Sem I SGPA, Sem II SGPA and Sem II CGPA are "
             "strongly collinear (CGPA is essentially their credit-weighted average), so individual signs "
             "are not interpretable; e.g. the positive Sem I SGPA coefficient is a collinearity artefact.\n")
    coefs = pd.concat([e["coefficients"] for e in out["explanations"].values()])
    P.append(md_table(r3(coefs[coefs["target"] == "any_F"]), ["feature", "coef_per_sd", "odds_ratio_per_sd"]))
    P.append("## Risk bands (selected model, out-of-fold)\n")
    P.append(md_table(r3(out["bands_oof"])))
    if not out["cgpa_cutoffs"].empty:
        P.append("Because the selected model uses Sem II CGPA only, the bands are equivalent to CGPA ranges:\n")
        P.append(md_table(r3(out["cgpa_cutoffs"])))
    P.append("### Calibration (out-of-fold)\n")
    P.append(md_table(r3(out["calibration"])))
    P.append("## Descriptive: first-attempt F rate by Sem II CGPA band (all three courses)\n")
    P.append(md_table(r3(out["descriptive"])))
    P.append("## Newest batch (no Sem III results yet) - aggregated risk bands\n")
    P.append(md_table(out["newest_bands"]))
    P.append("### Feature drift of the newest batch vs training batches\n")
    P.append(md_table(r3(out["drift"])))
    P.append("## Limitations\n")
    P.append("* About 60-70 events in total; confidence intervals are wide and per-course models are thin.\n"
             "* Prediction is of first-attempt F in the regular Sem III examination; supplementary/make-up "
             "results are not in the source sheets.\n"
             "* DX and other unverified codes are excluded from labels; if DX means non-pass, the "
             "sensitivity target is the closer definition.\n"
             "* Course content changed across schemes (e.g. CS31); the pooled target mixes these versions.\n"
             "* Risk scores are associations with past performance, not causes, and must not be used for "
             "decisions about individual students without academic review.\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(P))
    return path


if __name__ == "__main__":
    o = run()
    print("report:", write_report(o))
    print(json.dumps({k: v for k, v in o["decisions"].items()}, indent=2, default=str))
    print("selected:", o["selected"])
    for k, r in o["results"].items():
        print(k, r["selection_reasoning"])
