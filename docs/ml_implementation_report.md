# ML Intelligence Layer - Implementation Report

Final figures are from a clean end-to-end rebuild (`python -m src.ml.train_models all`), which
reproduced the previous run exactly. Detailed reports are in `reports/ml/`.

## 1. What was implemented

| Phase | Delivered |
|---|---|
| 1. Inspection | Repository, pipeline and all 36 result files inspected; data limitations documented before any code was written. |
| 2. Dataset | Layout-aware Excel/PDF extractor, SHA-256 duplicate detection, strict arithmetic validation, quarantine, attempt numbering, cross-checks, privacy redaction (`src/ml/inventory.py`, `course_extractor.py`, `validation.py`, `dataset_builder.py`). |
| 3. Features | Leakage-safe Sem I/II feature table with an automated cut-off assertion (`features.py`, `preprocessing.py`). |
| 4. Gateway prediction | Baselines, logistic regression and gradient boosting under cohort-based validation with a pre-declared selection rule; risk bands; calibration; explanations (`gateway_predictor.py`, `evaluation.py`). |
| 5. Further analyses | CGPA forecasts with intervals (`cgpa_predictor.py`); regular vs lateral statistics (`lateral_analysis.py`); curriculum-aware grade drift (`grade_drift.py`, `stats_utils.py`). |
| 6. Dashboard | "ML Insights (Analytical)" tab, six sections, aggregates only, isolated from the NBA tabs (`dashboard/ml_insights.py`; two small additions to `dashboard/app.py`). |
| 7. Verification | 46 tests (unit, integration on real data, leakage, headless dashboard); clean rebuild; NBA output re-verified; documentation (`docs/ml_layer.md`, `README.md`). |

The official NBA pipeline (`src/parser.py`, `src/calculator.py`, `src/exporter.py`,
`src/main.py`) was not modified. Its output was compared cell by cell after each phase: all 9
sheets identical, Criterion 4 total 57.03 / 65.

## 2. Datasets used

* **Source:** 36 result-sheet files in `RESULT_SHEETS_*` (34 Excel, 2 PDF). 8 are byte-identical
  copies of batch-21 sheets placed in other batch folders; they were excluded, leaving 28 unique files
  covering batches 21-25 (Sem I-VIII for 21 and 22, I-VI for 23, I-IV for 24, I-II for 25).
* **Validated dataset:** 43,460 student-course records for 1,112 students; 5,215 of 5,844
  student-terms validated (409 quarantined, 220 with a summary row only).
* **Quarantined:** the damaged cohort-23 Sem I sheet (239 student-terms, whole file), TAL results
  (83), and student-terms whose courses do not reconcile with the sheet totals (mostly pages
  missing from the source). Cohort-24 Sem I course rows are largely absent from the source file.
* **Cross-checks:** summary rows agree 100% with the department workbook `data/raw/21-25.xlsx`
  for batches 21-22 (including both PDFs) and batch-23 Sem I-III; they match the official parser's
  Z counts in 30 of 36 cohort-semesters, with all six differences explained by how the parser
  assigns serial-4xx (lateral) USNs.
* **Privacy:** no student names in any output (verified against 1,166 names from the sheets);
  per-student files are git-ignored.

## 3. Algorithms selected and why

| Task | Algorithm | Reason |
|---|---|---|
| Gateway failure risk | **Logistic regression on Sem II CGPA** (selected); compared with prevalence baseline, L2 logistic regression on 8 features, shallow gradient boosting | The pre-declared rule keeps the simplest model unless a complex one is significantly better. Neither alternative was (PR-AUC gain +0.033, 95% CI -0.062 to +0.115). The selected model is well calibrated and fully explainable as CGPA bands. |
| CGPA forecast | **Ridge regression** where it clearly beats carry-forward, otherwise **carry-forward** | CGPA is cumulative, so carry-forward is a strong baseline; ridge adds trend and backlog information. Tree models were not used: near-linear relation, small samples, poor extrapolation across batches. |
| Lateral entry | Mann-Whitney U + Cliff's delta, Fisher exact, Wilson intervals, Holm correction | Small, skewed groups; non-parametric tests and effect sizes; no predictive model is justified. |
| Grade drift | Chi-square + Cramer's V, Fisher per batch, Holm correction; course matching by code + title similarity | Detects distribution changes while keeping redesigned courses apart. |

Targets with too little data were **not** modelled: CS31 (22 events, none in batch 22) and CS32
(36 events) are reported descriptively. Sem IV core and first-year maths courses were inspected
and had similar or smaller event counts, so they were not added.

## 4. How models were evaluated

* Folds are **whole batches**, so no student appears in both training and test.
* **Forward chaining** (train on earlier batches, test on the next) is the headline; leave-one-batch-out
  gives one out-of-fold prediction per student for pooled metrics and bootstrap CIs.
* **Leakage control:** features use only Sem I/II results; an assertion checks every student's source
  terms precede their Sem III term; preprocessing is fitted inside training folds only.
* Every model is compared with a baseline (prevalence for classification, carry-forward for CGPA)
  using paired bootstrap tests on the same students.
* Classification metrics suited to ~10% prevalence: PR-AUC vs prevalence, ROC-AUC, Brier skill,
  calibration slope, recall/precision at the top 10% / 20%. Accuracy is not used.
* Missing Sem I/II records lead to exclusion (58 students, F rate 13.8% vs 9.5% included), not imputation.

## 5. Actual performance

**Gateway failure risk** (regular entrants, batches 21-24; pooled leave-one-batch-out)

| Target | Students | Failures | Prevalence | ROC-AUC (95% CI) | PR-AUC (95% CI) |
|---|---|---|---|---|---|
| F in any of CS31/32/34 (primary) | 661 | 63 | 0.095 | 0.946 (0.92-0.97) | 0.644 (0.52-0.76) |
| F/NE/AB in any (sensitivity) | 668 | 70 | 0.105 | 0.948 | 0.685 |
| CS34 only | 659 | 41 | 0.062 | 0.949 | 0.504 |

Forward chaining, primary target: ROC-AUC 0.956 / 0.955 / 0.960 for batches 22 / 23 / 24.
Calibration slope 0.99. Flagging the top 20% of students captures 89% of failures.

| Risk band | Sem II CGPA | Students | Actual F rate | Share of all F |
|---|---|---|---|---|
| High | below 7.1 | 95 | 55.8% | 84% |
| Medium | 7.1-8.0 | 78 | 7.7% | 10% |
| Low | 8.0 and above | 488 | 0.8% | 6% |

Batch 25 (Sem III not yet taken): 41 High, 23 Medium, 165 Low.

**CGPA forecasts** (pooled leave-one-batch-out)

| Target | From | Carry-forward MAE | Ridge MAE | Ridge R^2 | Used |
|---|---|---|---|---|---|
| Final CGPA | Sem II | 0.329 | 0.305 | 0.79 | carry-forward |
| Final CGPA | Sem IV | 0.230 | 0.162 | 0.95 | ridge |
| Final CGPA | Sem VI | 0.150 | 0.067 | 0.99 | ridge |
| Sem VI CGPA | Sem II | 0.324 | 0.276 | 0.88 | ridge |
| Sem VI CGPA | Sem IV | 0.151 | 0.122 | 0.98 | ridge |

80% intervals covered 72-83% of held-out students.

**Lateral entry:** lower SGPA in Sem III-IV (median 7.3-7.6 vs 8.5, Cliff's delta about -0.38,
Holm p < 0.001, same direction in every batch), narrowing and not significant from Sem V; higher
CS41 first-attempt F rate (10.6% vs 2.5%, Holm p = 0.029); no worse in the Sem III gateway courses;
similar backlog rates; fewer remain on schedule (75-95% vs 98-100%).

**Grade drift:** 56 courses compared, 16 flagged for review; 20 course codes reused for different
content (42 versions) and analysed separately; NE->DX and Pass->PP recording changes at batch 24.

## 6. Limitations that remain

* Small numbers: about 60-70 gateway failures, 65-68 lateral students, 2 batches with final CGPA;
  confidence intervals are wide.
* Only regular-examination results are in the sheets (no supplementary results).
* DX, PP, X, I, S, W (and legacy D, E) are unverified and excluded from targets. The data strongly
  suggest DX = NE and PP = Pass from batch 24; confirmation from the examination section is needed.
* Cohort-23 Sem I course data quarantined; cohort-24 Sem I course rows missing in the source.
* One course column (cohort-22 Sem VI "Mini Project") has no code in the source.
* Course-version matching is automatic and should be reviewed by faculty.
* NBA-side observations, flagged and not changed: duplicate folders create fake cohorts for some CAY
  selections; serial-4xx USNs are counted as regular members of their USN-year cohort.
* Pre-existing `requirements.txt` pins (pandas 2.2.1, streamlit 1.32.2) differ from the tested
  environment (pandas 3.0.5, streamlit 1.66.1) and were left unchanged.
* Predictions describe past associations; they are for aggregated planning, not decisions about
  individual students.

## 7. How to run the complete system

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt

python src/main.py                         # official NBA tables (unchanged)
python -m src.ml.train_models all          # ML dataset, models, analyses, reports (~2 min)
python -m pytest tests -q                  # 46 tests
streamlit run dashboard/app.py             # dashboard incl. "ML Insights (Analytical)" tab
```

Re-run `train_models all` after adding or replacing result sheets. See `docs/ml_layer.md` for
architecture and details.
