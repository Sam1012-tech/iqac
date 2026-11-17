"""
train_models.py - Command-line entry point for the ML layer.

    python -m src.ml.train_models dataset     # Phase 2: extract + validate dataset
    python -m src.ml.train_models gateway     # Phase 4: gateway failure-risk models
    python -m src.ml.train_models phase5      # Phase 5: CGPA, lateral entry, grade drift
    python -m src.ml.train_models all         # everything, in order

The official NBA pipeline (src/main.py) is independent and is not run here.
"""

import argparse
import json


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["dataset", "gateway", "phase5", "all"])
    step = ap.parse_args().step
    if step in ("dataset", "all"):
        from src.ml.dataset_builder import build
        from src.ml.reporting import write_report
        out = build()
        print(json.dumps(out["stats"], indent=2, default=str))
        print("dataset report:", write_report(out))
    if step in ("gateway", "all"):
        from src.ml import gateway_predictor
        out = gateway_predictor.run()
        print("selected model:", out["selected"])
        print("gateway report:", gateway_predictor.write_report(out))
    if step in ("phase5", "all"):
        from src.ml import cgpa_predictor, grade_drift, lateral_analysis
        print("cgpa report:", cgpa_predictor.run()["report"])
        print("lateral report:", lateral_analysis.run()["report"])
        print("drift report:", grade_drift.run()["report"])


if __name__ == "__main__":
    main()
