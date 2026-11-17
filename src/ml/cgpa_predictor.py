"""
cgpa_predictor.py - Phase 5A: CGPA prediction at Sem II / IV / VI checkpoints.

Targets
  cgpa_s8 : final CGPA (only batches 21, 22 have reached Sem VIII)
  cgpa_s6 : Sem VI CGPA (batches 21, 22, 23) - better validated because 3 cohorts exist

Features at checkpoint k use only semesters 1..k (summary block values):
  cgpa_k, sgpa_k, sgpa_(k-1), sgpa trend (sgpa_k - sgpa_1), cumulative uncleared
  credits up to k. Regular-entry, on-schedule students only (laterals have no
  Sem I/II and a CGPA over a different span; they are analysed separately).

Models
  carry_forward : predicted CGPA = CGPA at the checkpoint (the natural baseline:
                  CGPA is cumulative, so it is already a strong predictor)
  ridge         : linear ridge regression (alpha fixed at 1.0)
  Tree models were not run: the relation is close to linear, n is ~150-220 per
  cohort, and a tree cannot extrapolate across cohort-level shifts.

Validation: whole cohorts held out (forward chaining as headline; leave-one-
cohort-out pooled for CIs). Metrics: MAE, RMSE, R^2.
Pre-declared rule: ridge replaces carry_forward only if its pooled MAE is lower
with a paired-bootstrap 95% CI excluding 0 AND forward-chaining MAE is not worse.
Uncertainty: an 80% prediction interval = point +/- the 80th percentile of
absolute cross-validated residuals in the training cohorts; its coverage is then
measured on the held-out cohort.
"""

import json
import os
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.ml import config
from src.ml.evaluation import forward_chaining, leave_one_cohort_out

OUT_DIR = os.path.join(config.ML_REPORTS_DIR, "cgpa")
TARGETS = {"cgpa_s8": [2, 4, 6], "cgpa_s6": [2, 4]}
INTERVAL_LEVEL = 0.80
MIN_COHORTS = 2


def student_wide(student_terms: pd.DataFrame) -> pd.DataFrame:
    st = student_terms.copy()
    st["batch_cohort"] = st["batch_cohort"].astype(str).str.zfill(2)
    s = st[(st["entry_type"] == "Regular") & (st["registration_timing"] == "on_schedule")
           & (st["summary_status"] == "ok")]
    if s.duplicated(["usn", "semester"]).any():
        raise ValueError("duplicate on-schedule summary rows")
    s = s.assign(uncleared=s["credits_registered"] - s["credits_acquired"])
    w = s.pivot(index="usn", columns="semester", values=["sgpa", "cgpa", "uncleared"])
    w.columns = [f"{a}_s{b}" for a, b in w.columns]
    w = w.reindex(columns=[f"{a}_s{k}" for a in ("sgpa", "cgpa", "uncleared") for k in range(1, 9)])
    return s.drop_duplicates("usn").set_index("usn")[["batch_cohort"]].join(w)


def checkpoint_features(w: pd.DataFrame, k: int) -> pd.DataFrame:
    f = pd.DataFrame(index=w.index)
    f["cgpa_k"] = w[f"cgpa_s{k}"]
    f["sgpa_k"] = w[f"sgpa_s{k}"]
    f["sgpa_prev"] = w[f"sgpa_s{k - 1}"]
    f["sgpa_trend"] = w[f"sgpa_s{k}"] - w["sgpa_s1"]
    f["uncleared_cum"] = w[[f"uncleared_s{j}" for j in range(1, k + 1)]].sum(axis=1, min_count=k)
    return f


FEATS = ["cgpa_k", "sgpa_k", "sgpa_prev", "sgpa_trend", "uncleared_cum"]


def _ridge() -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=1.0))])


def _metrics(y, p) -> Dict[str, float]:
    return {"n": int(len(y)), "mae": float(mean_absolute_error(y, p)),
            "rmse": float(np.sqrt(mean_squared_error(y, p))), "r2": float(r2_score(y, p))}


def _paired_mae_diff(y, a, b, n_boot=2000, seed=0):
    y, a, b = map(np.asarray, (y, a, b))
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        d.append(np.abs(y[i] - a[i]).mean() - np.abs(y[i] - b[i]).mean())
    return float(np.abs(y - a).mean() - np.abs(y - b).mean()), float(np.quantile(d, .025)), float(np.quantile(d, .975))


def evaluate(w: pd.DataFrame, target: str, k: int) -> Dict[str, object]:
    f = checkpoint_features(w, k)
    d = f.join(w[["batch_cohort", target]]).rename(columns={target: "y"})
    n_all = int(d["y"].notna().sum())
    d = d.dropna(subset=FEATS + ["y"])
    excluded = n_all - len(d)
    cohorts = sorted(d["batch_cohort"].unique())
    if len(cohorts) < MIN_COHORTS:
        return {"skipped": f"only {len(cohorts)} cohort(s) with {target}"}

    rows, preds = [], []
    for scheme, folds in (("forward_chaining", forward_chaining), ("leave_one_cohort_out", leave_one_cohort_out)):
        for train_c, test_c in folds(cohorts):
            tr, te = d[d["batch_cohort"].isin(train_c)], d[d["batch_cohort"] == test_c]
            m = _ridge().fit(tr[FEATS], tr["y"])
            p_r = m.predict(te[FEATS])
            p_c = te["cgpa_k"].values
            # interval half-width from cross-validated residuals inside the training cohorts
            cv = cross_val_predict(_ridge(), tr[FEATS], tr["y"], cv=KFold(5, shuffle=True, random_state=0))
            q_r = float(np.quantile(np.abs(tr["y"] - cv), INTERVAL_LEVEL))
            q_c = float(np.quantile(np.abs(tr["y"] - tr["cgpa_k"]), INTERVAL_LEVEL))
            for name, p, q in (("ridge", p_r, q_r), ("carry_forward", p_c, q_c)):
                mm = _metrics(te["y"], p)
                mm.update({"target": target, "checkpoint": k, "model": name, "scheme": scheme,
                           "test_cohort": test_c, "train_cohorts": ",".join(train_c),
                           "interval_halfwidth": q,
                           "interval_coverage": float((np.abs(te["y"] - p) <= q).mean()),
                           "mean_error": float((p - te["y"]).mean())})
                rows.append(mm)
                preds.append(pd.DataFrame({"usn": te.index, "batch_cohort": test_c, "y": te["y"].values,
                                           "p": p, "model": name, "scheme": scheme}))
    folds_df = pd.DataFrame(rows)
    pr = pd.concat(preds, ignore_index=True)
    lo = pr[pr["scheme"] == "leave_one_cohort_out"].pivot_table(index="usn", columns="model", values="p")
    y = pr[pr["scheme"] == "leave_one_cohort_out"].drop_duplicates("usn").set_index("usn")["y"].reindex(lo.index)
    pooled = []
    for name in ("ridge", "carry_forward"):
        mm = _metrics(y, lo[name])
        mm.update({"target": target, "checkpoint": k, "model": name,
                   "fc_mean_mae": float(folds_df[(folds_df.model == name) & (folds_df.scheme == "forward_chaining")]["mae"].mean())})
        pooled.append(mm)
    pooled = pd.DataFrame(pooled)
    diff, dlo, dhi = _paired_mae_diff(y, lo["ridge"], lo["carry_forward"])
    pi = pooled.set_index("model")
    adopt = dhi < 0 and pi.loc["ridge", "fc_mean_mae"] <= pi.loc["carry_forward", "fc_mean_mae"]
    return {"folds": folds_df, "pooled": pooled, "excluded": excluded, "n": len(d), "cohorts": cohorts,
            "mae_diff_ridge_minus_carry": (diff, dlo, dhi),
            "selected": "ridge" if adopt else "carry_forward",
            "reason": ("ridge MAE lower with CI excluding 0 and forward chaining not worse" if adopt
                       else "ridge not adopted: " + ("MAE gain CI includes 0" if dhi >= 0 else "forward-chaining MAE worse"))}


CGPA_BANDS = [0, 6, 7, 8, 9, 10.01]
CGPA_BAND_LABELS = ["<6", "6-7", "7-8", "8-9", ">=9"]


def predict_current(w: pd.DataFrame, res: Dict[str, object]) -> pd.DataFrame:
    """Final-CGPA forecast for batches that have not reached Sem VIII, from each
    student's latest available checkpoint, using the model selected for that
    checkpoint and trained on all batches that have a final CGPA. Returns
    student-level rows (internal file); the dashboard shows aggregates only."""
    labelled = w[w["cgpa_s8"].notna()]
    rows = []
    done = set(labelled["batch_cohort"])   # batches with actual final CGPA are never forecast
    for b in sorted(set(w["batch_cohort"]) - done):
        wb = w[w["batch_cohort"] == b]
        for k in (6, 4, 2):
            key = f"cgpa_s8@s{k}"
            if key not in res or "selected" not in res[key]:
                continue
            fb = checkpoint_features(wb, k).dropna(subset=FEATS)
            if fb.empty:
                continue
            ft = checkpoint_features(labelled, k).join(labelled["cgpa_s8"]).dropna(subset=FEATS + ["cgpa_s8"])
            sel = res[key]["selected"]
            if sel == "ridge":
                m = _ridge().fit(ft[FEATS], ft["cgpa_s8"])
                p = m.predict(fb[FEATS])
                cv = cross_val_predict(_ridge(), ft[FEATS], ft["cgpa_s8"], cv=KFold(5, shuffle=True, random_state=0))
                q = float(np.quantile(np.abs(ft["cgpa_s8"] - cv), INTERVAL_LEVEL))
            else:
                p = fb["cgpa_k"].values
                q = float(np.quantile(np.abs(ft["cgpa_s8"] - ft["cgpa_k"]), INTERVAL_LEVEL))
            rows.append(pd.DataFrame({"usn": fb.index, "batch_cohort": b, "checkpoint": k, "model": sel,
                                      "predicted_final_cgpa": np.clip(p, 0, 10), "interval_halfwidth": q}))
            break   # latest checkpoint only
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def aggregate_current(pred: pd.DataFrame) -> pd.DataFrame:
    if pred.empty:
        return pred
    pred = pred.assign(band=pd.cut(pred["predicted_final_cgpa"], CGPA_BANDS, right=False, labels=CGPA_BAND_LABELS))
    g = pred.groupby(["batch_cohort", "checkpoint", "model", "band"], observed=False).size().unstack(fill_value=0)
    g = g.reset_index()
    meta = pred.groupby("batch_cohort").agg(students=("usn", "size"),
                                            mean_predicted=("predicted_final_cgpa", "mean"),
                                            interval_halfwidth=("interval_halfwidth", "first"))
    return g.merge(meta, left_on="batch_cohort", right_index=True)


def run(write: bool = True) -> Dict[str, object]:
    st = pd.read_csv(os.path.join(config.ML_DATA_DIR, "student_terms.csv"))
    w = student_wide(st)
    res = {}
    for target, ks in TARGETS.items():
        for k in ks:
            res[f"{target}@s{k}"] = evaluate(w, target, k)
    current = predict_current(w, res)
    out = {"results": res, "wide": w, "current_predictions": current,
           "current_aggregate": aggregate_current(current)}
    if write:
        os.makedirs(OUT_DIR, exist_ok=True)
        ok = {k: v for k, v in res.items() if "folds" in v}
        pd.concat([v["folds"] for v in ok.values()]).to_csv(os.path.join(OUT_DIR, "metrics_by_fold.csv"), index=False)
        pd.concat([v["pooled"] for v in ok.values()]).to_csv(os.path.join(OUT_DIR, "metrics_pooled_loco.csv"), index=False)
        summ = [{"setting": k, "n": v["n"], "excluded_missing_history": v["excluded"], "cohorts": ",".join(v["cohorts"]),
                 "mae_diff_ridge_minus_carry": v["mae_diff_ridge_minus_carry"][0],
                 "ci_low": v["mae_diff_ridge_minus_carry"][1], "ci_high": v["mae_diff_ridge_minus_carry"][2],
                 "selected": v["selected"], "reason": v["reason"]} for k, v in ok.items()]
        pd.DataFrame(summ).to_csv(os.path.join(OUT_DIR, "model_selection.csv"), index=False)
        out["current_aggregate"].to_csv(os.path.join(OUT_DIR, "current_batches_forecast_aggregate.csv"), index=False)
        pred_dir = os.path.join(config.ML_DATA_DIR, "predictions")
        os.makedirs(pred_dir, exist_ok=True)
        out["current_predictions"].to_csv(os.path.join(pred_dir, "cgpa_current_batches_forecast.csv"), index=False)
        out["report"] = write_report(out)
    return out


def write_report(out: Dict[str, object]) -> str:
    from src.ml.reporting import md_table
    ok = {k: v for k, v in out["results"].items() if "folds" in v}
    sel = pd.read_csv(os.path.join(OUT_DIR, "model_selection.csv"))
    pooled = pd.concat([v["pooled"] for v in ok.values()])
    folds = pd.concat([v["folds"] for v in ok.values()])
    fc = folds[folds["scheme"] == "forward_chaining"]
    P: List[str] = ["# Phase 5A - CGPA prediction\n",
                    "Generated by `python -m src.ml.cgpa_predictor`. Predictions are analytical estimates; "
                    "they never replace actual results or official NBA figures.\n",
                    "## Data available\n",
                    "* Final (Sem VIII) CGPA exists only for batches 21 and 22, so final-CGPA models can only be "
                    "validated by training on one cohort and testing on the other. Sem VI CGPA (batches 21-23) "
                    "is the better-validated target.\n"
                    "* Regular entrants, on-schedule summary rows only. Students missing any semester up to the "
                    "checkpoint or the target are excluded (counts below), not imputed.\n",
                    "## Model selection (pre-declared rule)\n", md_table(sel.round(3)),
                    "## Pooled leave-one-cohort-out metrics\n",
                    md_table(pooled.round(3), ["target", "checkpoint", "model", "n", "mae", "rmse", "r2", "fc_mean_mae"]),
                    "## Forward chaining (train on earlier cohort(s), test on the next) with 80% interval coverage\n",
                    md_table(fc.round(3), ["target", "checkpoint", "model", "test_cohort", "train_cohorts", "n", "mae",
                                           "rmse", "r2", "mean_error", "interval_halfwidth", "interval_coverage"]),
                    "## How to read this\n",
                    "* `carry_forward` predicts that CGPA stays where it is at the checkpoint. Because CGPA is "
                    "cumulative, this is already a strong prediction; a model must beat it to be worth using.\n"
                    "* `mean_error` > 0 means over-prediction. A non-zero mean error that changes between cohorts "
                    "signals cohort-level shifts the model cannot know in advance.\n"
                    "* `interval_halfwidth` is the +/- band expected to contain the actual CGPA for 80% of "
                    "students; `interval_coverage` is how often it did on the held-out cohort.\n",
                    "## Limitations\n",
                    "* Only 2 cohorts for final CGPA, 3 for Sem VI; estimates of error are themselves uncertain.\n"
                    "* Students who left, were detained or fell behind schedule have no on-schedule target and are "
                    "not represented.\n"
                    "* SGPA/CGPA are taken as printed; the institution's exact CGPA rule is not reproduced.\n"]
    path = os.path.join(OUT_DIR, "cgpa_report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(P))
    return path


if __name__ == "__main__":
    o = run()
    print(pd.read_csv(os.path.join(OUT_DIR, "model_selection.csv")).to_string())
    print("report:", o.get("report"))
