"""
decision.py
===========
Decides WHEN a risk score should become an alert, using decision theory,
and compares that with simple fixed rules.

The idea
--------
For each player the model gives a probability p that they are a case.
Raising an alert has two kinds of mistake, each with a rand cost:

    False positive (FP): we investigate an innocent player.
                         Cost C_FP = analyst time + customer friction.
    False negative (FN): we miss a real case.
                         Cost C_FN = money lost, fines, harm remediation.

Expected cost if we ALERT:        (1 - p) * C_FP
Expected cost if we DON'T alert:   p * C_FN

So alert when p * C_FN > (1 - p) * C_FP, which rearranges to

    p > p* = C_FP / (C_FP + C_FN)

Because missing a case costs far more than a false alarm, p* is small:
we should alert on players who are only a few percent likely to be cases.
That only works if the probabilities are calibrated (checked in model.py).

What it compares (all players, using out-of-fold scores)
--------------------------------------------------------
1. Fixed rules   generic industry-style rules (thresholds below)
2. Model @ 0.5   the "default" cut-off most people use
3. Model @ p*    the decision-theory threshold
4. Model @ 2 x p*  the suggested launch setting: fewer alerts, smaller team
                 (queue_sim.py shows why)

Writes
------
outputs/decision_summary.csv           cost, alerts, precision, recall per policy
outputs/figures/cost_curve.png         expected cost vs threshold, p* marked
data/pitwall.db  table alerts          players flagged under p* (feeds queue_sim.py)

Usage:  python src/decision.py
"""
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DB = Path("data/pitwall.db")
OUT = Path("outputs")

# ------------------------------------------------ cost assumptions (rand)
ANALYST_HOURLY = 400        # loaded cost of an analyst hour
REVIEW_HOURS = 0.75         # time to review one alert
FRICTION = 200              # goodwill cost of checking an innocent customer
REVIEW = ANALYST_HOURLY * REVIEW_HOURS

COSTS = {
    # C_FP: review + friction.  C_FN: blended cost of a missed case
    "fraud": {"C_FP": REVIEW + FRICTION, "C_FN": 20_000},  # bonus losses, AML penalty exposure
    "harm":  {"C_FP": REVIEW + FRICTION, "C_FN": 15_000},  # remediation, regulatory risk, lost customer
}


# Launch setting: both thresholds at this multiple of p*. p* prices each alert on
# its own; once the team size counts too, queue_sim.py finds the cheapest point
# near 2 x p*, because analysts come in whole people.
LAUNCH_K = 2


def p_star(c_fp, c_fn):
    """Decision-theory threshold: alert when p > C_FP / (C_FP + C_FN)."""
    return c_fp / (c_fp + c_fn)


def fixed_rules(f):
    """Generic rules of the kind many operators start with. Each is a yes/no
    flag on one feature, with no sense of how likely the player is to be a case."""
    fraud = (
        (f.near_ctr_deposits >= 1)                                  # deposit just under cash threshold
        | (f.shared_device >= 1)                                    # device used by another account
        | ((f.bonus_to_deposit >= 0.5) & (f.hours_to_first_withdrawal < 72))  # bonus then quick cash-out
        | ((f.stake_to_deposit < 1) & (f.total_deposit > 20_000))   # big deposits, little betting
    )
    harm = (
        (f.night_share > 0.3)                                       # a lot of play after midnight
        | (f.rapid_redeposits >= 3)                                 # repeated top-ups within an hour
        | (f.reversed_withdrawals >= 2)                             # cancelling withdrawals
    )
    return fraud.to_numpy(), harm.to_numpy()


def evaluate(flag, y, c_fp, c_fn):
    tp = int(np.sum(flag & (y == 1)))
    fp = int(np.sum(flag & (y == 0)))
    fn = int(np.sum(~flag & (y == 1)))
    return {
        "alerts": tp + fp, "true_pos": tp, "false_pos": fp, "missed": fn,
        "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
        "expected_cost": fp * c_fp + fn * c_fn,
    }


def main():
    with sqlite3.connect(DB) as con:
        df = pd.read_sql("""SELECT f.*, r.p_fraud, r.p_harm, l.is_fraud, l.is_at_risk
                            FROM player_features f
                            JOIN risk_scores r USING (player_id)
                            JOIN labels l USING (player_id)""", con)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)

    rule_fraud, rule_harm = fixed_rules(df)
    targets = {"fraud": ("p_fraud", "is_fraud", rule_fraud),
               "harm": ("p_harm", "is_at_risk", rule_harm)}

    rows, flags = [], {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (name, (score, label, rule_flag)) in zip(axes, targets.items()):
        p, y = df[score].to_numpy(), df[label].to_numpy()
        c = COSTS[name]
        t_star = p_star(c["C_FP"], c["C_FN"])

        policies = {"Fixed rules": rule_flag,
                    "Model @ 0.5": p > 0.5,
                    f"Model @ p* ({t_star:.3f})": p > t_star,
                    f"Model @ {LAUNCH_K} x p* ({LAUNCH_K * t_star:.3f})": p > LAUNCH_K * t_star}
        for policy, flag in policies.items():
            rows.append({"risk": name, "policy": policy, **evaluate(flag, y, c["C_FP"], c["C_FN"])})
        flags[name] = p > t_star

        # cost curve: expected cost at every possible threshold
        grid = np.logspace(-4, 0, 300)
        costs = [evaluate(p > t, y, c["C_FP"], c["C_FN"])["expected_cost"] for t in grid]
        best = grid[int(np.argmin(costs))]
        rule_cost = evaluate(rule_flag, y, c["C_FP"], c["C_FN"])["expected_cost"]
        ax.plot(grid, np.array(costs) / 1e6, label="Model, any threshold")
        ax.axvline(t_star, color="tab:green", ls="--", label=f"Theory p* = {t_star:.3f}")
        ax.axvline(best, color="tab:orange", ls=":", label=f"Best in data = {best:.3f}")
        ax.axvline(0.5, color="grey", ls=":", lw=0.8)
        ax.axhline(rule_cost / 1e6, color="tab:red", label="Fixed rules")
        ax.set(xscale="log", title=f"{name.capitalize()}: expected cost vs threshold",
               xlabel="Alert threshold (probability, log scale)", ylabel="Expected cost (R million)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "cost_curve.png", dpi=150)

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "decision_summary.csv", index=False)
    pd.set_option("display.width", 160)
    show = summary.copy()
    show["precision"] = (show.precision * 100).round(0).astype(int).astype(str) + "%"
    show["recall"] = (show.recall * 100).round(0).astype(int).astype(str) + "%"
    show["expected_cost"] = (show.expected_cost / 1e6).round(2).astype(str) + "m"
    print(show.to_string(index=False))

    for name in targets:
        s = summary[summary.risk == name].set_index("policy").expected_cost
        print(f"\n{name}: model @ p* costs R{(s.iloc[0] - s.iloc[2]) / 1e6:.2f}m less than fixed rules "
              f"({1 - s.iloc[2] / s.iloc[0]:.0%} lower)")

    # Alerts under the p* policy go to the investigation queue (next step).
    with sqlite3.connect(DB) as con:
        players = pd.read_sql("SELECT player_id, signup_ts FROM players", con)
    alerts = df[["player_id", "p_fraud", "p_harm"]].copy()
    alerts["fraud_alert"] = flags["fraud"].astype(int)
    alerts["harm_alert"] = flags["harm"].astype(int)
    alerts = alerts[(alerts.fraud_alert == 1) | (alerts.harm_alert == 1)].merge(players, on="player_id")
    with sqlite3.connect(DB) as con:
        alerts.to_sql("alerts", con, if_exists="replace", index=False)
    print(f"\n{len(alerts):,} players flagged under p*; saved to the alerts table for queue_sim.py")


if __name__ == "__main__":
    main()
