# student_project/student_project.py
"""
Student starter (broken by design) for CS4100/5100 Phase 1.
This file is intentionally TODO-heavy. Students must implement the functions
below to pass the tests.

Design goals:
- Clear error messages (NotImplementedError) instead of silent wrong types.
- Helpful guidance in docstrings about expected behavior.
- Safe to import (no heavy compute at import time).
"""

from pathlib import Path
import os
import pandas as pd
import numpy as np
from collections import Counter

REPO_ROOT = Path(__file__).resolve().parents[1]
GRADE_COLS = ["G1", "G2", "G3"]

# -------------------------
# Section A: Data Loading
# -------------------------
def load_data(path=None):
    """
    Load the student dataset.

    Behavior expected by autograder / tests:
    - If path is None:
        prefer "student-mat-mini.csv" in repo root (fast), else
        prefer "datasets/student-mat-mini.csv", else
        fall back to "datasets/student-mat.csv" or "student-mat.csv".
    - Return: pandas.DataFrame

    NOTE TO STUDENTS: Implement this to read CSV using the correct separator
    (UCI full dataset uses ';'). If you don't have the full dataset locally,
    run the provided generator script to create the mini CSV.

    Currently this function is left as a TODO for you to implement.
    """
    if path is None:
        candidates = [
            "student-mat-mini.csv",
            "datasets/student-mat-mini.csv",
            "datasets/student-mat.csv",
            "student-mat.csv",
        ]
        for name in candidates:
            for base in (Path.cwd(), REPO_ROOT):
                if (base / name).exists():
                    path = base / name
                    break
            if path is not None:
                break
        if path is None:
            raise FileNotFoundError(
                "Couldn't find student-mat-mini.csv or student-mat.csv "
                "in the repo root or datasets/"
            )

    # the full UCI file is ';' separated but the mini one uses ','
    # so peek at the header to pick the right onr
    with open(path, "r") as f:
        header = f.readline()
    sep = ";" if header.count(";") > header.count(",") else ","

    df = pd.read_csv(path, sep=sep)

    # grades should already be numbers, but just in case they came in as text
    for col in GRADE_COLS + ["absences"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    """
    Return a dictionary of summary statistics, e.g.:
        {"mean_G3": ..., "median_absences": ...}

    TODO: implement using load_data().
    """
    df = load_data()
    return {
        "mean_G3": float(df["G3"].mean()),
        "median_absences": float(df["absences"].median()),
    }


def compute_correlations():
    """
    Compute and return a pandas DataFrame of correlations (df.corr()) for numeric columns.

    TODO: implement using load_data().
    """
    df = load_data()
    return df.corr(numeric_only=True)


def preprocess_data(df):
    """
    Preprocess the provided DataFrame and return a processed DataFrame ready for modeling.

    Expected contract (must meet autograder checks):
    - Create target column 'at_risk' as: (df['G3'] < 10).astype(int)
    - Drop grade columns (G1, G2, G3) from the feature matrix to avoid leakage
    - Encode categorical variables (one-hot or similar) so NO object dtypes remain
    - Impute missing values
    - Scale numeric columns to [0,1] range
    - Return a pandas DataFrame that includes 'at_risk' and only numeric columns otherwise

    NOTE: Tests assert target is exactly (G3 < 10) and will fail if you change it.
    """
    df = df.copy()
    #target first, straight from the raw grades
    target = (df["G3"] < 10).astype(int)

    #  drop the grades (leakage0 and the at_risk column the mini csv already has
    X = df.drop(columns=[c for c in GRADE_COLS + ["at_risk"] if c in df.columns])

    num_cols = X.select_dtypes(include=np.number).columns
    cat_cols = X.columns.difference(num_cols)

    # fill gaps  instead of dropping rows os at_risk stays lined up with df
    for col in num_cols:
        if X[col].isnull().any():
            X[col] = X[col].fillna(X[col].median())
    for col in cat_cols:
        if X[col].isnull().any():
            X[col] = X[col].fillna(X[col].mode().iloc[0])

    X = pd.get_dummies(X, columns=list(cat_cols), dtype=int)
    X = X.astype(float)

    #min max scaling- its a constant column would divide by zero, so it just becomes 0.
    col_min = X.min()
    col_range = X.max() - col_min
    col_range[col_range == 0] = 1.0
    X = (X - col_min) / col_range

    X["at_risk"] = target.values
    return X


# -------------------------
# Section B: Gradient Boosting Pipeline (Broken starter)
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None):
    """
    Build and fit a sklearn Pipeline that includes:
      ("preprocessor", ColumnTransformer(...)) and ("classifier", GradientBoostingClassifier)

    - Must return a fitted sklearn-like pipeline with .predict() and preferably .predict_proba()
    - Tests expect a named step "preprocessor" to exist (if you return a Pipeline)

    TODO: implement. The starter returns an unfitted pipeline / raises if sklearn is missing.
    """
    try:
        from sklearn.pipeline import Pipeline
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.compose import ColumnTransformer, make_column_selector
        from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
    except Exception:
        raise NotImplementedError("sklearn not available in the environment; install dependencies.")

    if X_train is None or y_train is None:
        raise ValueError("train_gb_pipeline needs X_train and y_train")

    if not isinstance(X_train, pd.DataFrame):
        X_train = pd.DataFrame(X_train)

    #pickig columns by dtype. not by name - the tests sometimes pass a frame
    #with plain integer column labels. The scaler is fit on the training
    #split only, so so nothing from validation leaks in.
    preprocessor = ColumnTransformer([
        ("num", MinMaxScaler(), make_column_selector(dtype_include=np.number)),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         make_column_selector(dtype_include=object)),
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)),
    ])
    model.fit(X_train, y_train)
    return model


# -------------------------
# Section C: Random Forest (From Scratch) skeleton
# -------------------------
def gini(y):
    # gini impurity of a set of 0/1 labels
    if len(y) == 0:
        return 0.0
    p = np.bincount(y) / len(y)
    return 1.0 - np.sum(p ** 2)


class DecisionTree:
    def __init__(self, max_depth=None):
        """
        Simple DecisionTree skeleton. Students may implement any reasonable tree
        representation (tuple/dict/class with 'predict' method).
        """
        self.max_depth = max_depth
        self.tree = None
        # nodes are dicts: a leaf is {"leaf": True, "label": .., "proba": ..},
        # a split holds feature / threshold / left / right.
        # extra settings (the random forest overrides these after creating a tree):
        #   max_features - how many features to look at per split (None = all, "sqrt" also works)
        #   class_weight - "balanced" makes leaves weigh each class by n / (2 * class_count),
        #                  so the minority "at risk" class (about a third of students)
        #                  isn't drowned out
        self.min_samples_split = 2
        self.max_features = None
        self.random_state = None
        self.class_weight = None

    def _n_features_to_try(self, n_features):
        if self.max_features is None:
            return n_features
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        return max(1, min(n_features, int(self.max_features)))

    def _make_leaf(self, y):
        counts = np.bincount(y, minlength=2)
        return {
            "leaf": True,
            "label": int(np.argmax(counts * self._weights)),
            "proba": counts[1] / len(y) if len(y) else 0.0,
        }

    def _best_split(self, X, y):
        n_samples, n_features = X.shape
        parent = gini(y)
        best_gain, best_feat, best_thresh = 0.0, None, None

        k = self._n_features_to_try(n_features)
        features = self._rng.choice(n_features, size=k, replace=False)

        for feat in features:
            values = np.unique(X[:, feat])
            if len(values) < 2:
                continue
            # candidate thresholds = midpoints between near values.
            thresholds = (values[:-1] + values[1:]) / 2
            for t in thresholds:
                left = X[:, feat] <= t
                n_left = left.sum()
                child = (n_left * gini(y[left]) +
                         (n_samples - n_left) * gini(y[~left])) / n_samples
                gain = parent - child
                if gain > best_gain:
                    best_gain, best_feat, best_thresh = gain, feat, t

        return best_feat, best_thresh

    def _build(self, X, y, depth):
        # stop if the node is pure, too small, or we hit max depth
        if (len(np.unique(y)) == 1
                or len(y) < self.min_samples_split
                or (self.max_depth is not None and depth >= self.max_depth)):
            return self._make_leaf(y)

        feat, thresh = self._best_split(X, y)
        if feat is None:  # no split improves impurit
            return self._make_leaf(y)

        left = X[:, feat] <= thresh
        return {
            "leaf": False,
            "feature": int(feat),
            "threshold": float(thresh),
            "left": self._build(X[left], y[left], depth + 1),
            "right": self._build(X[~left], y[~left], depth + 1),
        }

    def fit(self, X, y):
        """Student: implement recursive split building and store in self.tree"""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        self._rng = np.random.default_rng(self.random_state)

        if self.class_weight == "balanced":
            counts = np.bincount(y, minlength=2).astype(float)
            counts[counts == 0] = 1.0
            self._weights = len(y) / (2 * counts)
        else:
            self._weights = np.ones(2)

        self.tree = self._build(X, y, depth=0)
        return self

    def _leaf_for(self, row):
        if self.tree is None:
            raise RuntimeError("DecisionTree: call fit() before predict()")
        node = self.tree
        while not node["leaf"]:
            if row[node["feature"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        return node

    def predict(self, X):
        """Student: implement prediction traversal using self.tree"""
        X = np.asarray(X, dtype=float)
        return np.array([self._leaf_for(row)["label"] for row in X])

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        p1 = np.array([self._leaf_for(row)["proba"] for row in X])
        return np.column_stack([1 - p1, p1])


class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        """
        RandomForest skeleton (bagging). Students must implement fit/predict.
        The autograder expects:
         - fit(X, y): populates self.trees (list of DecisionTree instances)
         - predict(X): returns a list/array of labels (same length as X)
        """
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []
        # on this small dataset using every feature at each split did better
        # than sqrt(n_features), so that's the default; the bootstrap is
        # still what makes the trees differ
        self.max_features = None
        self.class_weight = "balanced"

    def fit(self, X, y):
        """Student: implement bagging + DecisionTree training"""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        n = len(X)
        size = n if self.sample_size is None else int(self.sample_size)

        rng = np.random.default_rng(self.random_state)
        self.trees = []
        for _ in range(self.n_estimators):
            # bootstrap sample: draw rows with replacement
            idx = rng.choice(n, size=size, replace=True)
            tree = DecisionTree(max_depth=self.max_depth)
            tree.max_features = self.max_features
            tree.class_weight = self.class_weight
            tree.random_state = int(rng.integers(1_000_000_000))
            tree.fit(X[idx], y[idx])
            self.trees.append(tree)
        return self

    def predict(self, X):
        """Student: implement majority-vote across self.trees"""
        if not self.trees:
            raise RuntimeError("call fit() before predict()")
        X = np.asarray(X, dtype=float)
        all_preds = np.array([tree.predict(X) for tree in self.trees])  # (trees, rows)
        votes = [Counter(col.tolist()).most_common(1)[0][0] for col in all_preds.T]
        return np.array(votes)

    def predict_proba(self, X):
        # fraction of trees voting "at risk" - handy for ROC-AUC
        if not self.trees:
            raise RuntimeError("call fit() before predict_proba()")
        X = np.asarray(X, dtype=float)
        p1 = np.mean([tree.predict(X) for tree in self.trees], axis=0)
        return np.column_stack([1 - p1, p1])


# -------------------------
# Quick check of validation metrics:
#   python student_project/student_project.py              (mini dataset)
#   python student_project/student_project.py datasets/student-mat.csv
# -------------------------
def evaluate(path=None):
    from sklearn.model_selection import train_test_split
    from sklearn.dummy import DummyClassifier
    from sklearn.metrics import f1_score, roc_auc_score

    df = load_data(path)
    proc = preprocess_data(df)
    X = proc.drop(columns=["at_risk"])
    y = proc["at_risk"]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y)

    print(f"rows: {len(df)}  features: {X.shape[1]}  at risk: {y.mean():.1%}")
    print(f"train: {len(X_tr)}  validation: {len(X_te)}\n")

    dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    print(f"dummy           F1={f1_score(y_te, dummy.predict(X_te), zero_division=0):.3f}")

    gb = train_gb_pipeline(X_tr, y_tr)
    gb_f1 = f1_score(y_te, gb.predict(X_te), zero_division=0)
    gb_auc = roc_auc_score(y_te, gb.predict_proba(X_te)[:, 1])
    print(f"gradient boost  F1={gb_f1:.3f}  ROC-AUC={gb_auc:.3f}")

    rf = RandomForest(n_estimators=25, max_depth=5, random_state=42)
    rf.fit(X_tr.values, y_tr.values)
    rf_f1 = f1_score(y_te, rf.predict(X_te.values), zero_division=0)
    rf_auc = roc_auc_score(y_te, rf.predict_proba(X_te.values)[:, 1])
    print(f"random forest   F1={rf_f1:.3f}  ROC-AUC={rf_auc:.3f}")


if __name__ == "__main__":
    import sys
    evaluate(sys.argv[1] if len(sys.argv) > 1 else None)
