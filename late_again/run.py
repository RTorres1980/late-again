"""Train, tune, test once, and log everything.

    python -m late_again.run --data data --out results

Weights & Biases logging turns on when WANDB_API_KEY is set; without it the run is identical and
writes only local files.
"""

import argparse
import json
import os
import platform
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from .data import FEATURES, NUMERIC_FEATURES, clean, pair, read_zip, zip_path
from .evaluate import calibration, hits_at, metrics, paired_bootstrap
from .models import BUILDERS, GRID, SEED

PROJECT = "late-again"
TARGET = "new_late"


class Tracker:
    """A thin wrapper so the same code runs with or without Weights & Biases."""

    def __init__(self, group):
        self.on = bool(os.environ.get("WANDB_API_KEY"))
        self.group = group
        self.urls = {}

    def run(self, name, job_type, config, summary, tables=None, files=None, notes=None):
        if not self.on:
            return
        import wandb
        with wandb.init(project=os.environ.get("WANDB_PROJECT", PROJECT), name=name, job_type=job_type,
                        group=self.group, config=config, notes=notes) as r:
            for key, frame in (tables or {}).items():
                r.log({key: wandb.Table(dataframe=frame)})
            r.summary.update(summary)
            for art, (kind, paths, desc) in (files or {}).items():
                a = wandb.Artifact(art, type=kind, description=desc)
                for p in paths:
                    a.add_file(str(p))
                r.log_artifact(a)
            self.urls[name] = r.url


def budgets(n):
    return {"1%": max(1, round(n * 0.01)), "5%": max(1, round(n * 0.05))}


def describe(pairs):
    rows = []
    for (role, step), d in pairs.items():
        was = d["late_now"] == 1
        rows.append({"role": role, "step": step, "plans": len(d), "late_now": int(was.sum()),
                     "late_next": int(d["late_next"].sum()), "carried_forward": int(d["carried"].sum()),
                     "new_late": int(d["new_late"].sum()), "new_late_rate": d["new_late"].mean(),
                     "new_late_rate_if_late_now": d.loc[was, "new_late"].mean(),
                     "new_late_rate_if_clean_now": d.loc[~was, "new_late"].mean()})
    return pd.DataFrame(rows)


def permutation_drop(model, X, y, k, rounds=3, sample=150_000):
    """How many hits in the top 1% are lost when one feature is shuffled."""
    rng = np.random.default_rng(SEED)
    if len(X) > sample:
        i = rng.choice(len(X), sample, replace=False)
        X, y = X.iloc[i], y[i]
        k = max(1, round(sample * 0.01))
    X = X[FEATURES].reset_index(drop=True)
    base = hits_at(y, model.score(X), k)
    rows = []
    for f in FEATURES:
        lost = []
        for _ in range(rounds):
            Z = X.copy()
            Z[f] = Z[f].to_numpy()[rng.permutation(len(Z))]
            lost.append(base - hits_at(y, model.score(Z), k))
        rows.append({"feature": f, "share_of_hits_lost": float(np.mean(lost) / max(base, 1))})
    return pd.DataFrame(rows).sort_values("share_of_hits_lost", ascending=False).reset_index(drop=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--years", type=int, nargs=5, default=[2020, 2021, 2022, 2023, 2024])
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    y = {}
    for year in a.years:
        y[year] = clean(read_zip(zip_path(a.data, year), year))
        print(f"{year}: {len(y[year]):,} 401(k) plans, {y[year]['late_ind'].mean():.2%} reported late deposits", flush=True)
    a0, a1, a2, a3, a4 = a.years
    train, valid, test = pair(y[a0], y[a1], y[a2]), pair(y[a1], y[a2], y[a3]), pair(y[a2], y[a3], y[a4])
    steps = {("train", f"{a1} to {a2}"): train, ("validate", f"{a2} to {a3}"): valid, ("test", f"{a3} to {a4}"): test}
    data_table = describe(steps)
    print(data_table.to_string(index=False), flush=True)
    data_table.to_csv(out / "data_summary.csv", index=False)

    track = Tracker(group=f"{date.today():%Y-%m-%d}")
    track.run("data", "data", {"years": a.years, "source": "DOL Form 5500-SF, Latest files"},
              {"plans_in_test": len(test)}, tables={"data_summary": data_table},
              files={"data-summary": ("dataset", [out / "data_summary.csv"],
                                      "Counts by year step. No plan-level rows.")})

    # 1. Tune on the validation year.
    yt, yv = train[TARGET].to_numpy(), valid[TARGET].to_numpy()
    bv = budgets(len(valid))
    tuning, best = [], {}
    for name, grid in GRID.items():
        for i, params in enumerate(grid):
            m = metrics(yv, BUILDERS[name](**params).fit(train, yt).score(valid), bv)
            tuning.append({"model": name, **params, **m})
            print(f"tune {name} {params} AP={m['average_precision']:.4f} p@1%={m['precision@1%']:.3f}", flush=True)
            track.run(f"{name} {i + 1}", "tune", {"model": name, **params, "split": "validate"}, m)
            if name not in best or m["average_precision"] > best[name][0]:
                best[name] = (m["average_precision"], params)
    pd.DataFrame(tuning).to_csv(out / "tuning.csv", index=False)

    # 2. Refit on train + validation, then look at the test year once.
    both = pd.concat([train, valid], ignore_index=True)
    yb, ys = both[TARGET].to_numpy(), test[TARGET].to_numpy()
    bt = budgets(len(test))
    scores, fitted, results = {}, {}, {}
    for name in GRID:
        fitted[name] = BUILDERS[name](**best[name][1]).fit(both, yb)
        scores[name] = fitted[name].score(test)
        results[name] = {"params": best[name][1], "validation_average_precision": best[name][0],
                         **metrics(ys, scores[name], bt),
                         "calibration": calibration(ys, scores[name])}
        clean_now = (test["late_now"] == 0).to_numpy()
        results[name]["first_timers"] = metrics(ys[clean_now], scores[name][clean_now], budgets(clean_now.sum()))
        print(f"TEST {name}: AP={results[name]['average_precision']:.4f} "
              f"p@1%={results[name]['precision@1%']:.3f} p@5%={results[name]['precision@5%']:.3f}", flush=True)

    # The winner is picked on validation, so the test year cannot choose its own champion.
    trained = ("logistic regression", "gradient boosting")
    champion = max(trained, key=lambda n: best[n][0])
    rule = max(("last-year rule", "two-year rule"), key=lambda n: best[n][0])
    comparisons = {f"{champion} vs {r} @{b}": paired_bootstrap(ys, scores[champion], scores[r], k)
                   for r in ("last-year rule", "two-year rule") for b, k in bt.items()}
    drop = permutation_drop(fitted[champion], test, ys, bt["1%"])
    drop.to_csv(out / "importance.csv", index=False)

    # Robustness: does the ranking hold when carried-forward failures count as late too?
    any_late = {n: metrics(test["late_next"], s, bt) for n, s in scores.items()}

    model_file = out / "model.joblib"
    joblib.dump(fitted[champion].pipeline, model_file, compress=3)
    logit = fitted["logistic regression"].pipeline
    scaler = logit[0].named_transformers_["num"]
    names = list(logit[0].get_feature_names_out())
    (out / "logistic.json").write_text(json.dumps({
        "intercept": float(logit[-1].intercept_[0]),
        "numeric": {f: {"mean": float(mu), "scale": float(sd)} for f, mu, sd in zip(NUMERIC_FEATURES, scaler.mean_, scaler.scale_)},
        "coef": dict(zip(names, map(float, logit[-1].coef_[0]))),
    }, indent=1))

    payload = {
        "run_date": f"{date.today():%Y-%m-%d}", "years": a.years, "target": TARGET, "test_plans": len(test),
        "test_new_late": int(ys.sum()), "budgets": bt, "champion": champion, "best_rule": rule,
        "data": data_table.to_dict("records"), "results": results, "comparisons": comparisons,
        "any_late": any_late, "importance": drop.to_dict("records"),
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "pandas": pd.__version__},
    }

    for name in GRID:
        flat = {k: v for k, v in results[name].items() if isinstance(v, (int, float))}
        flat |= {f"first_timers/{k}": v for k, v in results[name]["first_timers"].items()}
        extra = {"tables": {"calibration": pd.DataFrame(results[name]["calibration"])}}
        if name == champion:
            extra["tables"]["importance"] = drop
            extra["files"] = {"late-again-model": ("model", [model_file, out / "logistic.json"],
                                                   f"{champion}, refit on {a1} to {a3}, tested on {a4}")}
        track.run(f"TEST {name}", "test", {"model": name, **best[name][1], "split": "test"}, flat, **extra)
    board = pd.DataFrame([{"model": n, "average_precision": r["average_precision"], "precision@1%": r["precision@1%"],
                           "precision@5%": r["precision@5%"], "recall@5%": r["recall@5%"], "brier": r["brier"]}
                          for n, r in results.items()])
    comp = pd.DataFrame([{"comparison": k, **v} for k, v in comparisons.items()])
    track.run("scoreboard", "summary", {"champion": champion}, {"test_plans": len(test)},
              tables={"scoreboard": board, "extra_late_plans_found": comp, "importance": drop, "data_summary": data_table})
    payload["wandb"] = track.urls
    (out / "results.json").write_text(json.dumps(payload, indent=1, default=float))
    print(board.to_string(index=False))
    print(comp.to_string(index=False))


if __name__ == "__main__":
    main()
