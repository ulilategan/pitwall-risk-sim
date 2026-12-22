"""
monte_carlo.py
==============
Are the headline results robust, or did we get lucky with one dataset
and one set of cost guesses?

Two layers of uncertainty
-------------------------
1. Data uncertainty: rebuild the whole player base with a different seed,
   recompute features, retrain the model (out-of-fold scores) and rerun the
   decision and queue steps.                                  (--runs seeds)
2. Assumption uncertainty: for each dataset, redraw the rand costs from
   plausible ranges (below) and recompute thresholds, costs and staffing.
                                                              (--draws per seed)

Every scenario gives one value for each headline metric. The spread across
scenarios gives a 90% interval (5th to 95th percentile) instead of a single
number, plus the share of scenarios where the model beats fixed rules.

Writes
------
outputs/monte_carlo_runs.csv       one row per scenario
outputs/monte_carlo_summary.csv    median and 90% interval per metric
outputs/figures/monte_carlo.png

Usage:  python src/monte_carlo.py --runs 20 --draws 200
        (about 20 seconds per run; try --runs 3 first to check it works)
"""
import argparse
import contextlib
import io
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

import generate_data
import queue_sim
from decision import LAUNCH_K, evaluate, fixed_rules, p_star
from model import drop_near_duplicates, make_model

OUT = Path("outputs")
SQL = Path("sql/features.sql")

# Plausible ranges for each cost assumption (uniform), in rand / hours.
RANGES = {
    "C_FN_fraud": (10_000, 40_000),
    "C_FN_harm": (7_500, 30_000),
    "analyst_hourly": (300, 550),
    "review_hours": (0.5, 1.0),
    "friction": (100, 400),
}
BASE = {"C_FN_fraud": 20_000, "C_FN_harm": 15_000, "analyst_hourly": 400,
        "review_hours": 0.75, "friction": 200}


def score_dataset(seed):
    """Build one synthetic dataset and return features, labels and out-of-fold scores."""
    tables = generate_data.build(10_000, 90, seed)
    # Each scenario's database lives in memory (":memory:"), so no temporary
    # file is written and nothing can be left locked on Windows.
    # contextlib.closing() makes sure the connection is closed afterwards.
    with contextlib.closing(sqlite3.connect(":memory:")) as con:
        for name, table in zip(["players", "transactions", "sessions", "labels"], tables):
            table.to_sql(name, con, if_exists="replace", index=False)
        con.executescript(SQL.read_text())
        df = pd.read_sql("""SELECT f.*, l.is_fraud, l.is_at_risk
                            FROM player_features f JOIN labels l USING (player_id)""", con)
    with contextlib.redirect_stdout(io.StringIO()):     # hide the "dropping ..." messages
        features = drop_near_duplicates(
            df, [c for c in df.columns if c not in ("player_id", "is_fraud", "is_at_risk")])
    X = df[features].to_numpy()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for score, target in (("p_fraud", "is_fraud"), ("p_harm", "is_at_risk")):
        df[score] = cross_val_predict(make_model(features), X, df[target], cv=cv,
                                      method="predict_proba")[:, 1]
    return df


def analysts_for_sla(lam, mu):
    """Smallest team meeting the SLA when each analyst reviews mu alerts per hour."""
    c = max(1, int(np.ceil(lam / mu)))
    while queue_sim.erlang_c(c, lam, mu)[2] < queue_sim.SLA_TARGET:
        c += 1
    return c


def scenario(df, rule_f, rule_h, a):
    """Headline metrics for one dataset under one set of cost assumptions."""
    review = a["analyst_hourly"] * a["review_hours"]
    c_fp = review + a["friction"]
    pf, ph = df.p_fraud.to_numpy(), df.p_harm.to_numpy()
    yf, yh = df.is_fraud.to_numpy(), df.is_at_risk.to_numpy()
    tf, th = p_star(c_fp, a["C_FN_fraud"]), p_star(c_fp, a["C_FN_harm"])

    mf, rf = evaluate(pf > tf, yf, c_fp, a["C_FN_fraud"]), evaluate(rule_f, yf, c_fp, a["C_FN_fraud"])
    mh, rh = evaluate(ph > th, yh, c_fp, a["C_FN_harm"]), evaluate(rule_h, yh, c_fp, a["C_FN_harm"])
    model_cost, rule_cost = mf["expected_cost"] + mh["expected_cost"], rf["expected_cost"] + rh["expected_cost"]

    # the same comparison at the launch setting (both thresholds at LAUNCH_K x p*)
    lf, lh = pf > LAUNCH_K * tf, ph > LAUNCH_K * th
    ef, eh = evaluate(lf, yf, c_fp, a["C_FN_fraud"]), evaluate(lh, yh, c_fp, a["C_FN_harm"])
    launch_cost = ef["expected_cost"] + eh["expected_cost"]
    rules_false = rf["false_pos"] + rh["false_pos"]
    launch_false = ef["false_pos"] + eh["false_pos"]

    hours = queue_sim.DAYS * queue_sim.HOURS_PER_DAY
    mu = 1 / a["review_hours"]
    lam = np.sum((pf > tf) | (ph > th)) / hours
    return {
        "fraud_saving_pct": 1 - mf["expected_cost"] / rf["expected_cost"],
        "harm_saving_pct": 1 - mh["expected_cost"] / rh["expected_cost"],
        "total_saving_R": rule_cost - model_cost,
        "model_beats_rules": model_cost < rule_cost,
        "fraud_recall_model": mf["recall"], "fraud_recall_rules": rf["recall"],
        "harm_recall_model": mh["recall"], "harm_recall_rules": rh["recall"],
        "alerts_per_hour": lam,
        "analysts_needed": analysts_for_sla(lam, mu),
        "false_alarms_rules": rules_false,
        "false_alarms_model": mf["false_pos"] + mh["false_pos"],
        "false_alarms_launch": launch_false,
        "launch_fraud_recall": ef["recall"], "launch_harm_recall": eh["recall"],
        "launch_saving_R": rule_cost - launch_cost,
        "launch_beats_rules": launch_cost < rule_cost,
        "launch_fewer_false_alarms": launch_false < rules_false,
        "launch_analysts_needed": analysts_for_sla(np.sum(lf | lh) / hours, mu),
        "rules_analysts_needed": analysts_for_sla(np.sum(rule_f | rule_h) / hours, mu),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20, help="number of synthetic datasets (seeds)")
    ap.add_argument("--draws", type=int, default=200, help="cost-assumption draws per dataset")
    args = ap.parse_args()
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2025)

    rows = []
    for run in range(args.runs):
        seed = 1000 + run
        df = score_dataset(seed)
        rule_f, rule_h = fixed_rules(df)
        auc = {"fraud_auc": roc_auc_score(df.is_fraud, df.p_fraud),
               "harm_auc": roc_auc_score(df.is_at_risk, df.p_harm)}
        # base-case assumptions first, then random draws
        draws = [BASE] + [{k: rng.uniform(*r) for k, r in RANGES.items()} for _ in range(args.draws)]
        for d, a in enumerate(draws):
            rows.append({"seed": seed, "draw": d, "base_case": d == 0, **a, **auc,
                         **scenario(df, rule_f, rule_h, a)})
        print(f"run {run + 1}/{args.runs} (seed {seed}): fraud AUC {auc['fraud_auc']:.3f}, "
              f"harm AUC {auc['harm_auc']:.3f}")
        # save progress after every dataset, so a crash never loses a long run
        pd.DataFrame(rows).to_csv(OUT / "monte_carlo_runs.csv", index=False)

    runs = pd.DataFrame(rows)
    runs.to_csv(OUT / "monte_carlo_runs.csv", index=False)

    metrics = ["fraud_auc", "harm_auc", "fraud_saving_pct", "harm_saving_pct", "total_saving_R",
               "fraud_recall_model", "fraud_recall_rules", "harm_recall_model", "harm_recall_rules",
               "alerts_per_hour", "analysts_needed",
               "false_alarms_rules", "false_alarms_model", "false_alarms_launch",
               "launch_fraud_recall", "launch_harm_recall", "launch_saving_R",
               "launch_analysts_needed", "rules_analysts_needed"]
    summary = pd.DataFrame({
        "median": runs[metrics].median(),
        "p5": runs[metrics].quantile(0.05),
        "p95": runs[metrics].quantile(0.95),
    })
    summary.to_csv(OUT / "monte_carlo_summary.csv")
    print(f"\n{len(runs):,} scenarios ({args.runs} datasets x {args.draws + 1} cost sets)\n")
    print(summary.round(3).to_string())
    print(f"\nModel at p* beats fixed rules in {runs.model_beats_rules.mean():.1%} of scenarios")
    base = runs[runs.base_case]
    print(f"Base-case costs only (data uncertainty): saving R{base.total_saving_R.median() / 1e6:.2f}m, "
          f"90% interval R{base.total_saving_R.quantile(.05) / 1e6:.2f}m to "
          f"R{base.total_saving_R.quantile(.95) / 1e6:.2f}m")
    print(f"At {LAUNCH_K} x p*: beats fixed rules on cost in {runs.launch_beats_rules.mean():.1%} of scenarios; "
          f"fewer false alarms in {base.launch_fewer_false_alarms.sum()} of {len(base)} datasets at base-case "
          f"costs and {runs.launch_fewer_false_alarms.mean():.0%} of all scenarios")
    print("Analysts needed, share of scenarios:")
    print(runs.analysts_needed.value_counts(normalize=True).sort_index().round(3).to_string())

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].hist(runs.total_saving_R / 1e6, bins=40, color="tab:blue")
    axes[0].axvline(0, color="black", lw=0.8)
    axes[0].set(title="Cost saving vs fixed rules", xlabel="R million per quarter", ylabel="Scenarios")
    axes[1].hist([runs.fraud_recall_rules, runs.fraud_recall_model], bins=30,
                 label=["Fixed rules", "Model @ p*"], color=["tab:red", "tab:blue"])
    axes[1].set(title="Share of fraud cases caught", xlabel="Recall")
    axes[1].legend()
    counts = runs.analysts_needed.value_counts().sort_index()
    axes[2].bar(counts.index.astype(str), counts.values / len(runs), color="tab:green")
    axes[2].set(title="Analysts needed to meet the SLA", xlabel="Team size", ylabel="Share of scenarios")
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "monte_carlo.png", dpi=150)
    print("\nSaved outputs/monte_carlo_runs.csv, outputs/monte_carlo_summary.csv, outputs/figures/monte_carlo.png")


if __name__ == "__main__":
    main()