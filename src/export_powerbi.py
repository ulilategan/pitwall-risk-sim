"""
export_powerbi.py
=================
Exports clean, tidy CSV files for the Power BI dashboard into data/powerbi/.

Run the pipeline first (generate_data, build_features, model, decision,
queue_sim, and optionally monte_carlo), then:

    python src/export_powerbi.py

Files written
-------------
players_scored.csv     one row per player: scores, true labels, alert flags,
                       rule flags, key features, signup date and alert date
alerts_daily.csv       alerts and deposits per day (for the "over time" chart)
threshold_curve.csv    cost, alerts, precision and recall at many thresholds
decision_summary.csv   fixed rules vs model @ 0.5 vs model @ p* vs model @ 2 x p*
queue_staffing.csv     Erlang C vs SimPy by team size
queue_tradeoff.csv     total cost by threshold multiplier and team size
monte_carlo_runs.csv   one row per Monte Carlo scenario (if it has been run)

About the alert date: the model scores each player on all their activity in
the 90-day window. For the time chart, an alert is dated to the player's
first withdrawal request (the usual review trigger for fraud and AML checks),
or to their latest deposit if they never withdrew. This is an assumption.
"""
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from decision import COSTS, evaluate, fixed_rules, p_star

DB = Path("data/pitwall.db")
OUTPUTS = Path("outputs")
EXPORT = Path("data/powerbi")


def main():
    EXPORT.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DB)) as con:
        df = pd.read_sql("""
            SELECT f.*, r.p_fraud, r.p_harm, r.is_test,
                   l.archetype, l.segment, l.is_fraud, l.is_at_risk,
                   p.province, p.age, p.signup_ts
            FROM player_features f
            JOIN risk_scores r USING (player_id)
            JOIN labels l      USING (player_id)
            JOIN players p     USING (player_id)""", con)
        trigger = pd.read_sql("""
            SELECT player_id,
                   COALESCE(MIN(CASE WHEN txn_type = 'withdrawal' THEN ts END),
                            MAX(CASE WHEN txn_type = 'deposit' THEN ts END)) AS trigger_ts
            FROM transactions GROUP BY player_id""", con)
        deposits = pd.read_sql("""SELECT DATE(ts) AS date, COUNT(*) AS deposits,
                                         ROUND(SUM(amount), 2) AS deposit_value
                                  FROM transactions WHERE txn_type = 'deposit'
                                  GROUP BY DATE(ts)""", con)

    # --------------------------------------------------- player-level table
    cf, ch = COSTS["fraud"], COSTS["harm"]
    tf, th = p_star(cf["C_FP"], cf["C_FN"]), p_star(ch["C_FP"], ch["C_FN"])
    rule_f, rule_h = fixed_rules(df)
    df = df.merge(trigger, on="player_id", how="left")
    out = pd.DataFrame({
        "player_id": df.player_id,
        "archetype": df.archetype,
        "segment": df.segment.fillna("n/a"),
        "is_fraud": df.is_fraud,
        "is_at_risk": df.is_at_risk,
        "p_fraud": df.p_fraud.round(5),
        "p_harm": df.p_harm.round(5),
        "fraud_alert": (df.p_fraud > tf).astype(int),
        "harm_alert": (df.p_harm > th).astype(int),
        "rule_fraud_flag": rule_f.astype(int),
        "rule_harm_flag": rule_h.astype(int),
        "province": df.province,
        "age": df.age,
        "kyc_verified": df.kyc_verified,
        "total_deposit": df.total_deposit.round(2),
        "total_withdrawal": df.total_withdrawal.round(2),
        "night_share": df.night_share.round(3),
        "shared_device": df.shared_device,
        "signup_date": pd.to_datetime(df.signup_ts).dt.date,
        "alert_date": pd.to_datetime(df.trigger_ts).dt.date,
        "in_test_set": df.is_test,
    })
    out["any_alert"] = ((out.fraud_alert == 1) | (out.harm_alert == 1)).astype(int)
    out["risk_band"] = pd.cut(np.maximum(out.p_fraud, out.p_harm), [-1, 0.02, 0.1, 0.5, 1.01],
                              labels=["Low", "Watch", "High", "Very high"]).astype(str)
    out.loc[out.any_alert == 0, "alert_date"] = None
    out.to_csv(EXPORT / "players_scored.csv", index=False)

    # --------------------------------------------------- alerts per day
    alerted = out[out.any_alert == 1]
    daily = (alerted.groupby("alert_date")
             .agg(fraud_alerts=("fraud_alert", "sum"), harm_alerts=("harm_alert", "sum"),
                  total_alerts=("player_id", "count"))
             .reset_index().rename(columns={"alert_date": "date"}))
    daily["date"] = daily.date.astype(str)
    daily = deposits.merge(daily, on="date", how="left").fillna(0)
    daily.to_csv(EXPORT / "alerts_daily.csv", index=False)

    # --------------------------------------------------- threshold curve
    rows = []
    for risk, score, label in (("fraud", "p_fraud", "is_fraud"), ("harm", "p_harm", "is_at_risk")):
        c = COSTS[risk]
        for t in np.round(np.logspace(-3, 0, 61), 5):
            rows.append({"risk": risk, "threshold": t,
                         **evaluate(df[score].to_numpy() > t, df[label].to_numpy(), c["C_FP"], c["C_FN"])})
    pd.DataFrame(rows).round(4).to_csv(EXPORT / "threshold_curve.csv", index=False)

    # --------------------------------------------------- copy step outputs
    staffing = OUTPUTS / "queue_staffing.csv"
    if staffing.exists():
        # simple column names for DAX, and blanks instead of "inf" (unstable queue),
        # which Power BI would otherwise read as text
        q = pd.read_csv(staffing).rename(columns={
            "P(wait)": "p_wait",
            "mean_wait_h (Erlang C)": "wait_erlang", "mean_wait_h (SimPy)": "wait_simpy",
            "within_SLA (Erlang C)": "sla_erlang", "within_SLA (SimPy)": "sla_simpy"})
        q.replace([np.inf, -np.inf], np.nan).round(4).to_csv(EXPORT / "queue_staffing.csv", index=False)
    else:
        print("  skipped queue_staffing.csv: run queue_sim.py first")

    for name in ("decision_summary.csv", "queue_tradeoff.csv", "monte_carlo_runs.csv"):
        src = OUTPUTS / name
        if src.exists():
            shutil.copy(src, EXPORT / name)
        else:
            print(f"  skipped {name}: run the step that creates it first")

    print(f"Exported to {EXPORT}/:")
    for f in sorted(EXPORT.glob("*.csv")):
        print(f"  {f.name:<24} {sum(1 for _ in open(f)) - 1:>7,} rows")


if __name__ == "__main__":
    main()
