"""
Phase 2, extension 2: stacking
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

from phase2.common import (load_full, cv_splits, score, summarize,
                           GBModel, RFModel, RESULTS_DIR, SEED)

INNER_FOLDS = 5
N_NEIGHBORS = 15   #  sqrt(316 training students), a common rule of thumb


class KNNModel:
    name = "k-nearest neighbours"

    def fit(self, X, y):
        # features are already scaled to [0, 1) by the Phase 1 preprocessing
        # so no single features dominates the distance
        self.model = KNeighborsClassifier(n_neighbors=N_NEIGHBORS).fit(X.values, y)
        return self

    def predict(self, X):
        return self.model.predict(X.values)

    def predict_proba(self, X):
        return self.model.predict_proba(X.values)[:, 1]


BASE_MODELS = [RFModel, GBModel, KNNModel]
AVERAGE = "simple average"
STACK = "stacking (RF + GB + kNN)"


def oof_probabilities(X_tr, y_tr, seed):
    """Out-of-fold probability from each base model for every training student."""
    oof = np.zeros((len(X_tr), len(BASE_MODELS)))
    inner = StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=seed)
    for a, b in inner.split(X_tr, y_tr):
        for j, Model in enumerate(BASE_MODELS):
            m = Model().fit(X_tr.iloc[a], y_tr.iloc[a])
            oof[b, j] = m.predict_proba(X_tr.iloc[b])
    return oof


def run_fold(fold, tr, te, X, y):
    X_tr, X_te = X.iloc[tr], X.iloc[te]
    y_tr, y_te = y.iloc[tr], y.iloc[te]
    rows = []

    oof = oof_probabilities(X_tr, y_tr, seed=SEED + fold)
    meta = LogisticRegression(class_weight="balanced").fit(oof, y_tr)

    # base models refit on the whole training fold, then scored on the test fold
    test_proba = np.zeros((len(X_te), len(BASE_MODELS)))
    for j, Model in enumerate(BASE_MODELS):
        m = Model().fit(X_tr, y_tr)
        test_proba[:, j] = m.predict_proba(X_te)
        rows.append({"method": Model.name, "fold": fold,
                     **score(y_te, m.predict(X_te), test_proba[:, j])})

    avg = test_proba.mean(axis=1)
    rows.append({"method": AVERAGE, "fold": fold,
                 **score(y_te, (avg >= 0.5).astype(int), avg)})

    stacked = meta.predict_proba(test_proba)[:, 1]
    rows.append({"method": STACK, "fold": fold,
                 **score(y_te, meta.predict(test_proba), stacked)})

    weights = dict(zip([m.name for m in BASE_MODELS], meta.coef_[0]))
    corr = pd.DataFrame(oof, columns=[m.name for m in BASE_MODELS]).corr()
    return rows, weights, corr


def compare(folds, reference):
    ref = folds[folds.method == reference].set_index("fold")
    out = []
    for method, g in folds.groupby("method", sort=False):
        rec = {"method": method}
        if method != reference:
            g = g.set_index("fold")
            for metric in ("f1", "auc"):
                diff = g[metric] - ref.loc[g.index, metric]
                rec[f"{metric}_wins_vs_RF"] = int((diff > 0).sum())
                rec[f"{metric}_p_vs_RF"] = (wilcoxon(diff).pvalue
                                           if (diff != 0).any() else 1.0)
        out.append(rec)
    return pd.DataFrame(out)


def run():
    X, y = load_full()
    splits = cv_splits(X, y)
    print(f"full dataset: {len(X)} students, {X.shape[1]} features, {y.mean():.1%} at risk")
    print(f"running {len(splits)} outer folds in parallel...\n")

    results = Parallel(n_jobs=-1)(
        delayed(run_fold)(f, tr, te, X, y) for f, (tr, te) in enumerate(splits))

    folds = pd.DataFrame([r for rows, _, _ in results for r in rows])
    folds["group"] = 0
    table = summarize(folds, ["method"]).merge(compare(folds, RFModel.name), on="method")

    weights = pd.DataFrame([w for _, w, _ in results])
    corr = sum(c for _, _, c in results) / len(results)

    RESULTS_DIR.mkdir(exist_ok=True)
    folds.drop(columns="group").to_csv(RESULTS_DIR / "stacking_folds.csv", index=False)
    table.to_csv(RESULTS_DIR / "stacking.csv", index=False)
    weights.to_csv(RESULTS_DIR / "stacking_meta_weights.csv", index=False)
    corr.to_csv(RESULTS_DIR / "stacking_prediction_correlation.csv")

    n = len(splits)
    print(f"mean ± std over {n} outer CV folds; wins/p = paired comparison with the RF alone\n")
    for _, r in table.iterrows():
        vs = "" if pd.isna(r.get("f1_wins_vs_RF")) else (
            f"   F1 beats RF in {int(r.f1_wins_vs_RF):>2}/{n} (p={r.f1_p_vs_RF:.3f}), "
            f"AUC in {int(r.auc_wins_vs_RF):>2}/{n} (p={r.auc_p_vs_RF:.3f})")
        print(f"  {r.method:<26} F1 {r.f1_mean:.3f} ± {r.f1_std:.3f}   "
              f"AUC {r.auc_mean:.3f} ± {r.auc_std:.3f}{vs}")

    print("\nmeta-model weights (logistic regression coefficients, mean ± std over folds):")
    for col in weights.columns:
        print(f"  {col:<26} {weights[col].mean():+.2f} ± {weights[col].std():.2f}")

    print("\ncorrelation between base models' out-of-fold probabilities (mean over folds):")
    print(corr.round(2).to_string())

    plot(table)


def plot(table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    text, muted, grid = "#191919", "#666666", "#e6e6e6"
    single, combo = "#257de0", "#f47230"
    order = [m.name for m in BASE_MODELS] + [AVERAGE, STACK]
    t = table.set_index("method").loc[order]

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    ypos = np.arange(len(order))[::-1]
    for ax, metric, label in [(axes[0], "f1", "F1"), (axes[1], "auc", "ROC-AUC")]:
        colors = [single] * len(BASE_MODELS) + [combo, combo]
        ax.errorbar(t[f"{metric}_mean"], ypos, xerr=t[f"{metric}_std"], fmt="none",
                    ecolor=grid, elinewidth=2, capsize=0, zorder=1)
        ax.scatter(t[f"{metric}_mean"], ypos, c=colors, s=70, zorder=2,
                   edgecolors="white", linewidths=1.5)
        for yv, v in zip(ypos, t[f"{metric}_mean"]):
            ax.annotate(f"{v:.3f}", (v, yv), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=9, color=text)
        rf = t.loc[RFModel.name, f"{metric}_mean"]
        ax.axvline(rf, color=muted, linestyle="--", linewidth=1)
        ax.set_title(f"{label} (mean ± 1 std over 15 CV folds)", color=text,
                     fontsize=11, loc="left")
        ax.grid(axis="x", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(grid)
        ax.tick_params(colors=muted, left=False)
    #print("outtt")
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels(order, color=text)
    axes[0].set_ylim(-0.6, len(order) - 0.4)
    fig.text(0.99, 0.01, "dashed line = Random Forest alone (best single model)",
             ha="right", fontsize=8, color=muted)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = RESULTS_DIR / "stacking.png"
    fig.savefig(out, dpi=150, facecolor="white")
    print(f"\nsaved {out.relative_to(RESULTS_DIR.parents[1])}")
    #print("doneeee")

if __name__ == "__main__":
    run()
