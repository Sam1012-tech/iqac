# ML Intelligence Layer

An analytical layer on top of the NBA Criterion 4 automation. It builds a validated
student-course dataset from the result sheets, predicts gateway-course failure risk and
CGPA, and analyses lateral-entry progression and grade trends.

**It is independent of the official NBA pipeline.** Nothing in `src/ml/` is imported by
`src/parser.py`, `src/calculator.py`, `src/exporter.py` or `src/main.py`, and none of them
were modified. ML outputs never replace actual results or official NBA figures.

---

## 1. Quick start

```bash
# install (adds scikit-learn and scipy to the existing requirements)
pip install -r requirements.txt
pip install -r requirements-dev.txt        # pytest, for the test suite

# build everything from the RESULT_SHEETS_* folders (about 2 minutes)
python -m src.ml.train_models all

# or step by step
python -m src.ml.train_models dataset      # Phase 2: extract + validate dataset
python -m src.ml.train_models gateway      # Phase 4: gateway failure-risk models
python -m src.ml.train_models phase5       # Phase 5: CGPA, lateral entry, grade drift

# tests (unit + integration + headless dashboard)
python -m pytest tests -q

# dashboard: the "ML Insights (Analytical)" tab
streamlit run dashboard/app.py
```

Re-run `train_models all` whenever result sheets are added or replaced. The dashboard reads
the generated files and never trains models itself.

---

## 2. Architecture

```
RESULT_SHEETS_*/*.xlsx|.pdf
        |
        v
inventory.py ........ SHA-256 hashing, duplicate detection, canonical copy
course_extractor.py . layout-aware extraction (Excel cells / PDF x-coordinates)
validation.py ....... reconciliation of course rows with each sheet's summary block
dataset_builder.py .. enrichment, de-duplication, quarantine, attempt numbering,
                      cross-checks, reports            -> ml_data/, reports/ml/
        |
        v
features.py ......... leakage-safe Sem I/II features for gateway prediction
preprocessing.py .... model pipelines (fitted inside training folds only)
evaluation.py ....... cohort-based folds, metrics, bootstrap CIs, calibration
gateway_predictor.py  gateway failure-risk models      -> reports/ml/gateway/, models/
cgpa_predictor.py ... CGPA forecasts                    -> reports/ml/cgpa/
lateral_analysis.py . regular vs lateral statistics     -> reports/ml/lateral/
grade_drift.py ...... course grade trends across batches -> reports/ml/drift/
stats_utils.py ...... Holm, Cliff's delta, Fisher, Wilson, Cramer's V
reporting.py ........ Markdown reports
train_models.py ..... command-line entry point
        |
        v
dashboard/ml_insights.py  read-only "ML Insights" tab (aggregates only)
```

### Key design decisions

| Decision | Why |
|---|---|
| Separate `src/ml/` package; dashboard tab isolated in `try/except` | The official NBA pipeline must not be affected by ML code or ML failures. |
| One positional model for Excel and PDF (rows of `(x, text)` tokens) | Sheets come in 5+ layouts; columns are read from each page's own GR/GP header instead of fixed indices. PDFs use pypdf text x-coordinates. |
| Validation by arithmetic against the sheet's own summary block | It is an exact, independent check that needs no hand labelling (see section 3). |
| File-level quarantine gate | A badly converted file can reconcile totals by coincidence while grades sit under the wrong course; such files are rejected as a whole. |
| Unverified grade codes stay `unknown` | DX, PP, X, I, S, W, D, E are never silently treated as pass or fail. |
| Students linked on base USN; `-T` suffix kept as raw | `-T` appears only in a student's first term. |
| Whole cohorts as validation folds | No student's records are split between training and test; forward chaining mirrors real use. |
| Simplest-adequate-model rule, declared before training | Prevents choosing a complex model on noise; with ~60-70 events this matters. |
| Aggregates only in the dashboard | Per-student predictions are internal files (`ml_data/predictions/`, git-ignored). |
| Generated outputs git-ignored (`ml_data/`, `reports/ml/`, `models/`) | They contain USNs and grades. No student names are written anywhere. |

---

## 3. Dataset (Phase 2)

One row per **student x course x term** (`ml_data/course_records.csv`) and one row per
**student x term** summary (`ml_data/student_terms.csv`).

Main fields: `usn`, `usn_raw`, `entry_type`, `batch_cohort`, `semester`, `academic_year`,
`registration_timing` (on schedule / later), `course_code_raw`, `base_code`,
`scheme_year`, `variant_tag`, `course_title`, `course_category_heuristic`, `ltps`,
`credits`, `grade_raw`, `grade_class`, `outcome`, `gp_raw`, `grade_point_scale`,
`observed_attempt_no`, `n_observed_attempts`, `source_file`, `sha256`, `source_ref`
(Excel row / PDF page:y), and summary values `credits_acquired`, `credits_registered`,
`sgpa`, `cgpa`, `tgp_prev`, `cuml_points`.

**Strict validation (all three must hold for a student-term):**

* V1 `sum(course GP) == CUML PNTS - TGP PRV`
* V2 `sum(credits of passed courses) == CRDT ACQ`
* V3 `sum(credits of all course rows) == CRDT REGD`

Plus a file gate (fewer than 50% of student-terms valid, or >10% of complete course sets
with wrong points, quarantines the file's course data). Summary rows are additionally
cross-checked with `data/raw/21-25.xlsx` and with the official parser's Z counts.

**Grade codes**

| Code(s) | Treatment |
|---|---|
| O, A+, A, B+, B, C, P | graded pass (O=10 ... P=4; checked against GP for 98-100% of rows) |
| F | graded fail |
| Pass / Fail | non-graded pass / fail |
| NE, AB | not eligible / absent (separate outcomes, not counted as F) |
| TAL | result pending (never converted to a number) |
| D, E | legacy scale, `legacy_unverified` |
| DX, PP, X, I, S, W | `unknown` until confirmed |

Evidence in the reports strongly suggests **DX replaced NE and PP replaced Pass from batch
24**; once the examination section confirms this, update `src/ml/grades.py`.

---

## 4. Models and analyses

### Gateway course failure risk (primary)
* **Question:** at the start of Sem III, risk of an F on the first attempt of CS31, CS32 or CS34.
* **Population:** regular entrants, batches 21-24 (laterals have no Sem I/II record).
* **Features (Sem I/II only):** Sem I SGPA, Sem II SGPA, Sem II CGPA, backlog credits per
  semester, Sem II F count, Sem II NE/AB count, Sem II maths grade point.
* **Candidates:** prevalence baseline, Sem II CGPA-only logistic regression, L2 logistic
  regression (all features), shallow histogram gradient boosting.
* **Rule:** the simpler model is kept unless a more complex one improves pooled PR-AUC with a
  paired-bootstrap CI excluding 0 and is not worse in forward chaining.
* **Minimum data:** a target is modelled only with >= 40 events and >= 1 event in every batch
  (CS31 and CS32 fail this and are reported descriptively).
* **Metrics:** PR-AUC (vs prevalence), ROC-AUC, Brier skill, calibration slope,
  recall/precision when flagging the top 10% / 20%. Accuracy is deliberately not reported.

### CGPA forecasts
Ridge regression vs "carry forward" (CGPA stays as it is), at Sem II/IV/VI checkpoints, for
Sem VI CGPA (3 batches) and final CGPA (2 batches). MAE, RMSE, R^2, and an 80% interval whose
coverage is measured on held-out batches. Tree models were not used (near-linear relation,
small samples, poor extrapolation across batches).

### Regular vs lateral entry
SGPA by semester (Mann-Whitney U, Cliff's delta), semester backlog and course F rates
(Fisher exact), Sem III-VI mean SGPA, progression and bridge courses (AM31/AM41). Holm
correction; per-batch differences shown. CGPA is not compared (different spans). No causal
claims.

### Grade drift
Courses matched by base code **and** normalised title (similarity >= 0.85), so reused codes
(e.g. CS44 Networking -> Operating Systems) are never compared. Chi-square / Cramer's V
across batches and Fisher tests per batch, Holm-adjusted; flags are prompts for faculty
review, not judgements about examination difficulty.

---

## 5. Outputs

| Path | Content |
|---|---|
| `ml_data/course_records.csv` | validated student-course-attempt dataset |
| `ml_data/student_terms.csv` | per student-term summary with validation status |
| `ml_data/quarantine/` | quarantined rows with reasons |
| `ml_data/features/`, `ml_data/predictions/` | model inputs and per-student predictions (internal) |
| `models/` | fitted gateway models + `gateway_model_card.json` |
| `reports/ml/phase2_data_report.md` | inventory, duplicates, validation, quarantine, unknown codes |
| `reports/ml/gateway/gateway_report.md` | gateway models, metrics, bands, calibration |
| `reports/ml/cgpa/cgpa_report.md` | CGPA forecasts |
| `reports/ml/lateral/lateral_report.md` | regular vs lateral analysis |
| `reports/ml/drift/drift_report.md` | grade trends and curriculum changes |

---

## 6. Limitations

* Small numbers: about 60-70 gateway failures, 65-68 lateral students, 2 batches with final CGPA.
* Only regular examinations are in the sheets; supplementary results are not available.
* Cohort-23 Sem I course data are quarantined (damaged Excel conversion) and cohort-24 Sem I
  course rows are mostly missing from the source; their summary rows are valid.
* Unverified grade codes (DX, PP, ...) are excluded from targets until confirmed.
* Course titles are matched automatically; the version list should be reviewed by faculty.
* Predictions describe past associations and must not be used for decisions about
  individual students without academic review.
* Tested with Python 3.13, pandas 3.0.5, streamlit 1.66.1, scikit-learn 1.9.1, scipy 1.18.1.
  The pre-existing pins in `requirements.txt` (pandas 2.2.1, streamlit 1.32.2) differ from
  this environment and were left unchanged.
