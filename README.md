# IQAC-NBA-Decision-Support

This project aims to analyse 8-semester student academic results and generate IQAC (Internal Quality Assurance Cell) KPIs, NBA-oriented metrics, comprehensive reports, and decision-support insights.

## Components

| Component | Entry point | Purpose |
|---|---|---|
| Official NBA Criterion 4 pipeline | `python src/main.py` | Tables 4A-4.5.1 and `reports/NBA_Criterion_4_Final_Tables.xlsx` |
| ML intelligence layer | `python -m src.ml.train_models all` | Validated student-course dataset, gateway failure-risk and CGPA models, lateral-entry and grade-drift analysis |
| Dashboard | `streamlit run dashboard/app.py` | NBA tabs plus a separate "ML Insights (Analytical)" tab |

Setup and architecture: [docs/architecture_and_setup.md](docs/architecture_and_setup.md).
ML layer (architecture, algorithms, features, evaluation, limitations, how to run): [docs/ml_layer.md](docs/ml_layer.md).

The ML layer is independent of the NBA pipeline and never changes official NBA figures; its
predictions and analyses support review and planning only.

## Quick start

```bash
pip install -r requirements.txt
python src/main.py                         # official NBA tables
python -m src.ml.train_models all          # ML dataset, models and reports (~2 min)
streamlit run dashboard/app.py             # dashboard
pip install -r requirements-dev.txt && python -m pytest tests -q   # tests
```
