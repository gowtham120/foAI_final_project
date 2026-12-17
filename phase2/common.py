"""
Shared bits for the Phase 2 experiments and Every experiment uses the same data 
(the FULL UCI file, as Phase 2 requires)
and the same evaluation: repeated stratified k-fold cross validation with
F1 and ROC-AUC. That way numbers from different script can be compared
directly with each other and with the Phase 1 baseline. """

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score

from student_project import load_data, preprocess_data, train_gb_pipeline, RandomForest

REPO_ROOT = Path(__file__).resolve().parents[1]
FULL_DATA = REPO_ROOT / "datasets" / "student-mat.csv"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

SEED = 42
N_SPLITS = 5
N_REPEATS = 3


def load_full():
    """Full dataset run through the Phase 1 preprocessing. Returns (X, y)."""
    df = load_data(FULL_DATA)
    proc = preprocess_data(df)
    X = proc.drop(columns=["at_risk"])
    y = proc["at_risk"]
    return X, y


# Thin wrappers so both Phase 1 models look the same from the outside:
class GBModel:
    name = "Gradient Boosting"

    def fit(self, X, y):
        self.model = train_gb_pipeline(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]


class RFModel:
    name = "Random Forest (scratch)"

    def __init__(self, n_estimators=25, max_depth=5, random_state=SEED):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X, y):
        self.model = RandomForest(n_estimators=self.n_estimators,
                                  max_depth=self.max_depth,
                                  random_state=self.random_state)
        self.model.fit(np.asarray(X, dtype=float), np.asarray(y))
        return self

    def predict(self, X):
        return self.model.predict(np.asarray(X, dtype=float))

    def predict_proba(self, X):
        return self.model.predict_proba(np.asarray(X, dtype=float))[:, 1]


# Evaluation
def cv_splits(X, y):
    """The same 15 (5 folds x 3 repeats) train/test splits for every experiment."""
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS,
                                   random_state=SEED)
    return list(rskf.split(X, y))


def score(y_true, y_pred, y_proba):
    return {
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc": roc_auc_score(y_true, y_proba),
    }


def cross_validate(X, y, make_model):
    """
    Fit a fresh model on every training fold and score it on the test fold.
    make_model is a zero-arg function returning an unfitted model.
    Returns one row per fold.
    """
    rows = []
    for i, (tr, te) in enumerate(cv_splits(X, y)):
        model = make_model().fit(X.iloc[tr], y.iloc[tr])
        s = score(y.iloc[te], model.predict(X.iloc[te]), model.predict_proba(X.iloc[te]))
        rows.append({"fold": i, **s})
    return pd.DataFrame(rows)


def summarize(fold_df, group_cols):
    """Mean and std of f1/auc over folds, one row per group."""
    out = fold_df.groupby(list(group_cols), sort=False)[["f1", "auc"]].agg(["mean", "std"])
    out.columns = [f"{metric}_{stat}" for metric, stat in out.columns]
    return out.reset_index()
