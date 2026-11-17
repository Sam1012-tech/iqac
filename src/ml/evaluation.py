"""
evaluation.py - Validation schemes and metrics for the ML layer.

Validation design
-----------------
* Rows are students (or student-course pairs that are always split by student),
  and folds are whole cohorts, so no student's records are ever split between
  training and test.
* forward_chaining : train on earlier cohorts, test on the next one
                     (21 -> 22, 21-22 -> 23, 21-23 -> 24). This mirrors real use.
* leave_one_cohort_out : each cohort is predicted by a model trained on all
                     other cohorts; gives one out-of-fold prediction per student
                     for pooled metrics. Because some training cohorts are later
                     than the test cohort it is a secondary check, not the
                     headline.

Metrics for a rare binary outcome
---------------------------------
Accuracy is not reported as a headline: with ~10% positives, predicting "pass"
for everyone scores ~90%. Reported instead:
  * PR-AUC (average precision) - compare with prevalence (its no-skill value)
  * ROC-AUC
  * Brier score and Brier skill vs a constant forecast at the training prevalence
  * recall / precision when the top K% highest-risk students are flagged
  * calibration: mean predicted vs observed rate, and calibration slope
"""

from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def forward_chaining(cohorts: Sequence[str]) -> Iterator[Tuple[List[str], str]]:
    cs = sorted(cohorts)
    for i in range(1, len(cs)):
        yield cs[:i], cs[i]


def leave_one_cohort_out(cohorts: Sequence[str]) -> Iterator[Tuple[List[str], str]]:
    cs = sorted(cohorts)
    for c in cs:
        yield [x for x in cs if x != c], c


def _top_k(y: np.ndarray, p: np.ndarray, frac: float) -> Tuple[float, float]:
    k = max(1, int(round(frac * len(p))))
    idx = np.argsort(-p, kind="stable")[:k]
    tp = y[idx].sum()
    pos = y.sum()
    return (tp / pos if pos else np.nan), tp / k


def calibration_slope(y: np.ndarray, p: np.ndarray) -> float:
    """Slope of a logistic recalibration of y on logit(p); 1 = ideal, <1 = over-confident."""
    if len(np.unique(y)) < 2:
        return np.nan
    eps = 1e-6
    lp = np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps))).reshape(-1, 1)
    m = LogisticRegression(C=1e6, max_iter=1000).fit(lp, y)
    return float(m.coef_[0][0])


def binary_metrics(y, p, train_prevalence: Optional[float] = None, flag_fracs=(0.1, 0.2)) -> Dict[str, float]:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    out: Dict[str, float] = {"n": int(len(y)), "positives": int(y.sum()),
                             "prevalence": float(y.mean()) if len(y) else np.nan}
    both = len(np.unique(y)) == 2
    out["roc_auc"] = float(roc_auc_score(y, p)) if both else np.nan
    out["pr_auc"] = float(average_precision_score(y, p)) if both else np.nan
    out["brier"] = float(brier_score_loss(y, p))
    ref = train_prevalence if train_prevalence is not None else out["prevalence"]
    ref_brier = float(np.mean((ref - y) ** 2))
    out["brier_skill"] = 1 - out["brier"] / ref_brier if ref_brier > 0 else np.nan
    out["mean_predicted"] = float(p.mean())
    out["calibration_slope"] = calibration_slope(y, p) if both else np.nan
    for f in flag_fracs:
        r, pr = _top_k(y, p, f)
        out[f"recall_top{int(f * 100)}"] = float(r)
        out[f"precision_top{int(f * 100)}"] = float(pr)
    return out


def bootstrap_ci(y, p, metric: Callable[[np.ndarray, np.ndarray], float], n_boot: int = 1000,
                 seed: int = 0, alpha: float = 0.05) -> Tuple[float, float]:
    """Percentile bootstrap over rows (rows are distinct students)."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(metric(y[idx], p[idx]))
    if not vals:
        return (np.nan, np.nan)
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def paired_bootstrap_diff(y, p_a, p_b, metric: Callable[[np.ndarray, np.ndarray], float],
                          n_boot: int = 1000, seed: int = 0) -> Tuple[float, float, float]:
    """Metric(a) - metric(b) on the same resampled students: (point, lo, hi)."""
    y = np.asarray(y, dtype=int)
    a = np.asarray(p_a, dtype=float)
    b = np.asarray(p_b, dtype=float)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(metric(y[idx], a[idx]) - metric(y[idx], b[idx]))
    point = metric(y, a) - metric(y, b)
    return float(point), float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))


def calibration_table(y, p, bins: Sequence[float]) -> List[Dict[str, float]]:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    rows = []
    edges = list(bins)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < edges[-1] else (p >= lo) & (p <= hi)
        rows.append({"bin": f"{lo:.2f}-{hi:.2f}", "n": int(m.sum()),
                     "mean_predicted": float(p[m].mean()) if m.any() else np.nan,
                     "observed_rate": float(y[m].mean()) if m.any() else np.nan,
                     "positives": int(y[m].sum())})
    return rows
