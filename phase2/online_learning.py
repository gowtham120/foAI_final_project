"""
Phase 2, extension 3: online learning.
"""

import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.model_selection import train_test_split

from student_project import RandomForest
from phase2.common import load_full, score, RESULTS_DIR, SEED

N_REPEATS = 10
TEST_SIZE = 0.25
START = 50          # students available at the start
BATCH = 25          # students per arriving batch
N_TREES = 25
N_REPLACE = 5       # trees swapped per online update
MAX_DEPTH = 5

STATIC, ONLINE, RETRAIN = "static", "online update", "full retrain"


def new_trees(X, y, n, seed):
    """n bootstrapped trees, built with the Phase 1 RandomForest code."""
    return RandomForest(n_estimators=n, max_depth=MAX_DEPTH, random_state=seed).fit(X, y).trees


def forest_from(trees):
    rf = RandomForest(n_estimators=len(trees), max_depth=MAX_DEPTH)
    rf.trees = list(trees)
    return rf


def evaluate(rf, X_te, y_te):
    return score(y_te, rf.predict(X_te), rf.predict_proba(X_te)[:, 1])


def run_repeat(rep, X, y):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X.values, y.values, test_size=TEST_SIZE, stratify=y.values,
        random_state=SEED + rep)

    # arrival order of the training students
    rng = np.random.default_rng(SEED + rep)
    order = rng.permutation(len(X_tr))
    X_tr, y_tr = X_tr[order], y_tr[order]

    sizes = list(range(START, len(X_tr), BATCH)) + [len(X_tr)]
    rows = []
    cost = {STATIC: 0, ONLINE: 0, RETRAIN: 0}       # trees built so far
    seconds = {STATIC: 0.0, ONLINE: 0.0, RETRAIN: 0.0}

    for step, n_seen in enumerate(sizes):
        Xs, ys = X_tr[:n_seen], y_tr[:n_seen]
        seed = SEED + 1000 * rep + step

        if step == 0:
            # everyone starts from the same forest built on the first 50 students
            t = time.perf_counter()
            start_trees = new_trees(Xs, ys, N_TREES, seed)
            build = time.perf_counter() - t
            static = forest_from(start_trees)
            online = forest_from(start_trees)
            retrain = forest_from(start_trees)
            for s in cost:
                cost[s] += N_TREES
                seconds[s] += build
        else:
            # online: drop the oldest trees, add new ones trained on everything seen
            t = time.perf_counter()
            online = forest_from(online.trees[N_REPLACE:] + new_trees(Xs, ys, N_REPLACE, seed))
            seconds[ONLINE] += time.perf_counter() - t
            cost[ONLINE] += N_REPLACE

            # full retrain: rebuild the whole forest
            t = time.perf_counter()
            retrain = forest_from(new_trees(Xs, ys, N_TREES, seed))
            seconds[RETRAIN] += time.perf_counter() - t
            cost[RETRAIN] += N_TREES

        for name, rf in [(STATIC, static), (ONLINE, online), (RETRAIN, retrain)]:
            rows.append({"repeat": rep, "step": step, "n_seen": n_seen, "strategy": name,
                         "trees_built": cost[name], "train_seconds": seconds[name],
                         **evaluate(rf, X_te, y_te)})
    return rows


def paired(df, a, b, metric):
    """Per-repeat comparison of strategy a vs b (one number per repeat)."""
    pa = df[df.strategy == a].set_index("repeat")[metric]
    pb = df[df.strategy == b].set_index("repeat")[metric]
    diff = pa - pb.loc[pa.index]
    p = wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
    return diff.mean(), int((diff > 0).sum()), p


def run():
    X, y = load_full()
    print(f"full dataset: {len(X)} students, {X.shape[1]} features, {y.mean():.1%} at risk")
    print(f"{N_REPEATS} simulated arrival orders, start with {START} students, "
          f"batches of {BATCH}...\n")

    results = Parallel(n_jobs=-1)(delayed(run_repeat)(r, X, y) for r in range(N_REPEATS))
    df = pd.DataFrame([row for rows in results for row in rows])

    curve = (df.groupby(["strategy", "step", "n_seen"], sort=False)
               [["f1", "auc", "trees_built", "train_seconds"]]
               .agg(["mean", "std"]))
    curve.columns = [f"{m}_{s}" for m, s in curve.columns]
    curve = curve.reset_index()

    RESULTS_DIR.mkdir(exist_ok=True)
    df.to_csv(RESULTS_DIR / "online_learning_runs.csv", index=False)
    curve.to_csv(RESULTS_DIR / "online_learning.csv", index=False)

    last = df.step.max()
    final = df[df.step == last]
    # average over all steps after the start = how good the model was "along the way"
    along = df[df.step > 0].groupby(["repeat", "strategy"], as_index=False)[["f1", "auc"]].mean()

    n_seen = sorted(df.n_seen.unique())
    show = [n_seen[0], n_seen[len(n_seen) // 2], n_seen[-1]]
    n_test = len(X) - n_seen[-1]
    print(f"mean over {N_REPEATS} repeats (test group = {n_test} students)\n")
    print(f"  {'strategy':<14}" + "".join(f"  seen={n:<3} F1 / AUC   " for n in show)
          + "  trees built   train time")
    for s in (STATIC, ONLINE, RETRAIN):
        c = curve[curve.strategy == s].set_index("n_seen")
        cells = "".join(f"  {c.loc[n, 'f1_mean']:.3f} / {c.loc[n, 'auc_mean']:.3f}      "
                        for n in show)
        end = c.loc[n_seen[-1]]
        print(f"  {s:<14}{cells}  {int(end.trees_built_mean):>5}        "
              f"{end.train_seconds_mean:5.1f} s")

    print(f"\npaired over the {N_REPEATS} repeats (wins = repeats where the first is better)")
    for label, data in [("at the end (all students seen)", final),
                        ("averaged over all updates", along)]:
        print(f"  {label}:")
        for a, b in [(ONLINE, STATIC), (ONLINE, RETRAIN)]:
            for metric in ("f1", "auc"):
                d, w, p = paired(data, a, b, metric)
                print(f"    {a} vs {b:<13} {metric.upper():<4} {d:+.3f}   "
                      f"wins {w:>2}/{N_REPEATS}   p={p:.3f}")

    plot(curve)


def plot(curve):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    text, muted, grid = "#191919", "#666666", "#e6e6e6"
    colors = {STATIC: "#8c8c8c", ONLINE: "#f47230", RETRAIN: "#257de0"}

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for ax, metric, label in [(axes[0], "f1", "F1"), (axes[1], "auc", "ROC-AUC")]:
        for s in (STATIC, RETRAIN, ONLINE):
            c = curve[curve.strategy == s]
            mean, std = c[f"{metric}_mean"], c[f"{metric}_std"]
            ax.fill_between(c.n_seen, mean - std, mean + std, color=colors[s],
                            alpha=0.10, linewidth=0)
            ax.plot(c.n_seen, mean, color=colors[s], linewidth=2, marker="o",
                    markersize=5, markeredgecolor="white", markeredgewidth=1.2, label=s)
        ax.set_title(f"{label} on held-out students", color=text, fontsize=11, loc="left")
        ax.set_xlabel("students seen so far", color=muted)
        ax.set_ylabel(f"{label} (mean of 10 runs, band = ±1 std)", color=muted)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
        ax.tick_params(colors=muted)
    axes[0].legend(frameon=False, loc="lower right", labelcolor=text)
    fig.tight_layout()
    out = RESULTS_DIR / "online_learning.png"
    fig.savefig(out, dpi=150, facecolor="white")
    print(f"\nsaved {out.relative_to(RESULTS_DIR.parents[1])}")


if __name__ == "__main__":
    run()
