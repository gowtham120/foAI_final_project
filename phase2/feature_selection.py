"""
Phase 2, extension 1: feature selection.

"""

from collections import Counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from student_project import load_data
from phase2.common import (load_full, cv_splits, score, summarize,
                           GBModel, RFModel, RESULTS_DIR, FULL_DATA, SEED)

MODELS = [GBModel, RFModel]
MI_K = [5, 10, 15, 20, 30]
ELIM_SIZES = [43, 35, 30, 25, 20, 15, 10, 5]   # backward elimination schedule
INNER_FOLDS = 3
PERM_REPEATS = 5

BASELINE = "all 56 features (Phase 1)"
DEDUP = "duplicates removed"
MI = "mutual information, top k"
PERM = "permutation elimination"
PERM_NESTED = "permutation, k chosen by nested CV"


# 1. duplicate yes or no columns
def duplicate_dummies(X):
    """
    For every original categorical column with exactly two values, the
    one-hot encoding made two complementary columns. Return the one to drop
    from each pair (keeps "_yes" for yes/no questions).
    """
    raw = load_data(FULL_DATA)
    drop = []
    for col in raw.columns:
        if pd.api.types.is_numeric_dtype(raw[col]) or raw[col].nunique() != 2:
            continue
        pair = sorted(c for c in X.columns if c.startswith(col + "_"))
        drop.append(pair[0])
    return drop

# mutual information ranking 
def mi_ranking(X_train, y_train):
    discrete = (X_train.nunique() <= 5).values
    # after scaling a 1-5 scale looks like 0, 0.25, ... so turn those back
    # into integer codes 0, 1, 2, ... (sklearn expects whole-number categories)
    X_codes = X_train.copy()
    for col in X_train.columns[discrete]:
        X_codes[col] = X_train[col].rank(method="dense").astype(int)
    mi = mutual_info_classif(X_codes, y_train, discrete_features=discrete,
                             random_state=SEED)
    return pd.Series(mi, index=X_train.columns).sort_values(ascending=False)


# 3, permutation importance + backward elimination
def permutation_importance(clf, X_val, y_val, rng):
    """Mean drop in ROC-AUC when each column of X_val is shuffled.
    AUC rather than F1 because F1 on ~80 rows jumps around a lot."""
    X_val = X_val.copy()
    base = roc_auc_score(y_val, clf.predict_proba(X_val)[:, 1])
    drops = np.zeros(X_val.shape[1])
    for j in range(X_val.shape[1]):
        original = X_val[:, j].copy()
        for _ in range(PERM_REPEATS):
            X_val[:, j] = rng.permutation(original)
            drops[j] += base - roc_auc_score(y_val, clf.predict_proba(X_val)[:, 1])
        X_val[:, j] = original
    return drops / PERM_REPEATS


def elimination_path(X_tr, y_tr, seed):
    """
    Backward elimination on one outer training fold.

    At every size in ELIM_SIZES: run an inner 3-fold CV, which gives
      - an inner F1/AUC for each model with the current features (used later
        to pick k without touching the outer test fold)
      - permutation importances, averaged over the inner folds
    then keep the most important features for the next, smaller size.
    """
    rng = np.random.default_rng(seed)
    inner = list(StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=seed)
                 .split(X_tr, y_tr))
    features = list(X_tr.columns)
    path = []

    for i, k in enumerate(ELIM_SIZES):
        importance = np.zeros(len(features))
        inner_scores = {m.name: [] for m in MODELS}

        for a, b in inner:
            Xa, Xb = X_tr.iloc[a][features], X_tr.iloc[b][features]
            ya, yb = y_tr.iloc[a], y_tr.iloc[b]

            gb = GradientBoostingClassifier(random_state=SEED).fit(Xa.values, ya)
            importance += permutation_importance(gb, Xb.values, yb.values, rng)
            inner_scores[GBModel.name].append(
                f1_score(yb, gb.predict(Xb.values), zero_division=0))

            rf = RFModel().fit(Xa, ya)
            inner_scores[RFModel.name].append(
                f1_score(yb, rf.predict(Xb), zero_division=0))

        path.append({
            "k": k,
            "features": features,
            "inner_f1": {m: float(np.mean(s)) for m, s in inner_scores.items()},
        })

        if i + 1 < len(ELIM_SIZES):
            order = np.argsort(importance)[::-1]
            features = [features[j] for j in order[:ELIM_SIZES[i + 1]]]

    return path


# one outer fold - every method, both models
def run_fold(fold, tr, te, X_all, dedup_cols, y):
    X_tr_all, X_te_all = X_all.iloc[tr], X_all.iloc[te]
    y_tr, y_te = y.iloc[tr], y.iloc[te]
    X_tr, X_te = X_tr_all[dedup_cols], X_te_all[dedup_cols]

    rows = []

    def evaluate(method, k, cols, models=MODELS, X_train=X_tr, X_test=X_te):
        for Model in models:
            m = Model().fit(X_train[cols], y_tr)
            s = score(y_te, m.predict(X_test[cols]), m.predict_proba(X_test[cols]))
            rows.append({"method": method, "model": Model.name, "k": k,
                         "fold": fold, **s})

    evaluate(BASELINE, X_all.shape[1], list(X_all.columns),
             X_train=X_tr_all, X_test=X_te_all)
    evaluate(DEDUP, len(dedup_cols), dedup_cols)

    ranking = mi_ranking(X_tr, y_tr)
    for k in MI_K:
        evaluate(MI, k, list(ranking.index[:k]))

    path = elimination_path(X_tr, y_tr, seed=SEED + fold)
    for step in path[1:]:                     # path[0] is the dedup set again
        evaluate(PERM, step["k"], step["features"])

    chosen = {}
    for Model in MODELS:
        # best inner F1; on a tie prefer the smaller feature set
        best = max(path, key=lambda s: (round(s["inner_f1"][Model.name], 6), -s["k"]))
        evaluate(PERM_NESTED, best["k"], best["features"], models=[Model])
        chosen[Model.name] = best["features"]

    size10 = next(s["features"] for s in path if s["k"] == 10)
    return rows, ranking, size10, chosen


# 
def compare_to_baseline(folds):
    """Fold-by-fold comparison with the baseline (same splits)."""
    base = folds[folds.method == BASELINE].set_index(["model", "fold"])
    out = []
    for (method, model, k), g in folds.groupby(["method", "model", "k"], sort=False):
        if method == BASELINE:
            continue
        g = g.set_index(["model", "fold"])
        rec = {"method": method, "model": model, "k": k}
        for metric in ("f1", "auc"):
            diff = g[metric] - base.loc[g.index, metric]
            rec[f"{metric}_wins"] = int((diff > 0).sum())
            rec[f"{metric}_p"] = (wilcoxon(diff).pvalue
                                  if (diff != 0).any() else 1.0)
        out.append(rec)
    return pd.DataFrame(out)


def run():
    X, y = load_full()
    drop = duplicate_dummies(X)
    dedup_cols = [c for c in X.columns if c not in drop]
    splits = cv_splits(X, y)
    print(f"full dataset: {len(X)} students, {X.shape[1]} features "
          f"({len(dedup_cols)} after removing {len(drop)} duplicate yes/no columns), "
          f"{y.mean():.1%} at risk")
    print(f"running {len(splits)} outer folds in parallel (takes a few minutes)...\n")

    results = Parallel(n_jobs=-1)(
        delayed(run_fold)(f, tr, te, X, dedup_cols, y)
        for f, (tr, te) in enumerate(splits))

    folds = pd.DataFrame([r for rows, *_ in results for r in rows])
    # nested-k rows have a different k in each fold; group them as one method
    nested = folds.method == PERM_NESTED
    chosen_k = folds[nested].groupby("model").k.median()
    folds.loc[nested, "k"] = -1

    table = summarize(folds, ["method", "model", "k"])
    stats = compare_to_baseline(folds)
    table = table.merge(stats, on=["method", "model", "k"], how="left")

    RESULTS_DIR.mkdir(exist_ok=True)
    folds.to_csv(RESULTS_DIR / "feature_selection_folds.csv", index=False)
    table.to_csv(RESULTS_DIR / "feature_selection.csv", index=False)

    n = len(splits)
    mi_mean = pd.concat([r[1] for r in results], axis=1).mean(axis=1)
    size10 = Counter(f for r in results for f in r[2])
    kept = {m.name: Counter(f for r in results for f in r[3][m.name]) for m in MODELS}
    ranking = pd.DataFrame({
        "mean_MI": mi_mean.round(4),
        "perm_top10_folds": pd.Series(size10),
        **{f"kept_nested_{m.__name__}": pd.Series(kept[m.name]) for m in MODELS},
    }).fillna(0).sort_values(["perm_top10_folds", "mean_MI"], ascending=False)
    ranking.to_csv(RESULTS_DIR / "feature_ranking.csv")

    print_report(table, chosen_k, ranking, n)
    plot(table, X.shape[1], len(dedup_cols))


def print_report(table, chosen_k, ranking, n):
    def line(r, label):
        f1_vs = "" if pd.isna(r.f1_wins) else (
            f"  beats baseline in {int(r.f1_wins):>2}/{n} folds (p={r.f1_p:.3f})")
        return (f"  {label:<52} F1 {r.f1_mean:.3f} ± {r.f1_std:.3f}   "
                f"AUC {r.auc_mean:.3f} ± {r.auc_std:.3f}{f1_vs}")

    print(f"mean ± std over {n} outer CV folds; p = paired Wilcoxon test on F1 vs baseline")
    for model in [m.name for m in MODELS]:
        t = table[table.model == model]
        print(f"\n{model}")
        print(line(t[t.method == BASELINE].iloc[0], BASELINE))
        print(line(t[t.method == DEDUP].iloc[0], f"{DEDUP} (k=43)"))
        for method in (MI, PERM):
            g = t[t.method == method]
            best = g.loc[g.f1_mean.idxmax()]
            print(line(best, f"{method}, best k={int(best.k)} (optimistic)"))
        r = t[t.method == PERM_NESTED].iloc[0]
        print(line(r, f"{PERM_NESTED} (median k={int(chosen_k[model])})"))

    print(f"\nfeatures kept most often in the size-10 permutation set (out of {n} folds):")
    for name, r in ranking.head(12).iterrows():
        print(f"  {name:<18} {int(r.perm_top10_folds):>2}/{n}   (mean MI {r.mean_MI:.4f})")


def plot(table, n_all, n_dedup):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    text, muted, grid = "#191919", "#666666", "#e6e6e6"
    colors = {MI: "#257de0", PERM: "#f47230"}

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True)
    for col, model in enumerate([m.name for m in MODELS]):
        t = table[table.model == model]
        base = t[t.method == BASELINE].iloc[0]
        dedup = t[t.method == DEDUP].iloc[0]
        for row, (metric, label) in enumerate([("f1", "F1"), ("auc", "ROC-AUC")]):
            ax = axes[row, col]
            ax.axhline(base[f"{metric}_mean"], color=muted, linestyle="--", linewidth=1.2)
            ax.annotate(f"all {n_all} features  {base[f'{metric}_mean']:.3f}",
                        (5, base[f"{metric}_mean"]), textcoords="offset points",
                        xytext=(0, 5), fontsize=8, color=muted)
            for method in (MI, PERM):
                g = t[t.method == method].sort_values("k")
                # both curves start from the de-duplicated set
                ks = list(g.k) + [n_dedup]
                means = list(g[f"{metric}_mean"]) + [dedup[f"{metric}_mean"]]
                ax.plot(ks, means, color=colors[method], linewidth=2, marker="o",
                        markersize=6, markeredgecolor="white", markeredgewidth=1.5,
                        label=method if (row, col) == (0, 0) else None)
            ax.set_title(f"{model}: {label}", color=text, fontsize=11, loc="left")
            ax.grid(axis="y", color=grid, linewidth=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(grid)
            ax.tick_params(colors=muted)
            if col == 0:
                ax.set_ylabel(f"{label} (mean of {15} CV folds)", color=muted)
            if row == 1:
                ax.set_xlabel(f"features kept  ({n_dedup} = duplicates removed)", color=muted)

    ticks = sorted(set(MI_K + ELIM_SIZES))
    axes[1, 0].set_xticks(ticks)
    axes[1, 1].set_xticks(ticks)
    fig.legend(loc="upper center", ncol=2, frameon=False, labelcolor=text,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = RESULTS_DIR / "feature_selection.png"
    fig.savefig(out, dpi=150, facecolor="white")
    print(f"\nsaved {out.relative_to(RESULTS_DIR.parents[1])}")


if __name__ == "__main__":
    run()
