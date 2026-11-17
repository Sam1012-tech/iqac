"""
preprocessing.py - Model pipelines. All preprocessing (imputation, scaling) is
fitted inside each training fold only, so test-cohort statistics never leak in.

Imputation is applied only to features documented as allowed-missing in
features.py (Sem II maths grade point); `add_indicator=True` keeps an explicit
was-missing column so missingness is visible to the model rather than hidden.
"""

from typing import List

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Model hyper-parameters are fixed in advance, not tuned on the test cohorts
# (with ~70 events, tuning would mostly fit noise).
LOGREG_C = 1.0
GBOOST_PARAMS = dict(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=20,
                     l2_regularization=1.0, random_state=0)

MODEL_FEATURES = {
    "prevalence": None,          # constant forecast = training prevalence
    "cgpa_only": ["cgpa_s2"],    # simple, transparent baseline
}


def make_pipeline(kind: str, features: List[str]) -> Pipeline:
    if kind == "prevalence":
        return Pipeline([("model", DummyClassifier(strategy="prior"))])
    if kind == "cgpa_only":
        return Pipeline([("scale", StandardScaler()),
                         ("model", LogisticRegression(C=LOGREG_C, max_iter=1000))])
    if kind == "logreg":
        return Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                         ("scale", StandardScaler()),
                         ("model", LogisticRegression(C=LOGREG_C, max_iter=1000))])
    if kind == "gboost":
        return Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                         ("model", HistGradientBoostingClassifier(**GBOOST_PARAMS))])
    raise ValueError(kind)


def features_for(kind: str, all_features: List[str]) -> List[str]:
    if kind == "prevalence":
        return all_features[:1]   # ignored by the dummy model
    return MODEL_FEATURES.get(kind) or all_features
