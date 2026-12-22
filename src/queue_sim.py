"""
queue_sim.py
============
Can the investigation team keep up with the alerts?

Alerts arrive at random and wait in a queue until one of c analysts is free.
That is the classic M/M/c queue:
    M  arrivals are random (a Poisson process, rate lambda per hour)
    M  review times are random (exponential, average 1/mu hours)
    c  analysts working in parallel

Erlang C formula (exact for M/M/c)
----------------------------------
    a   = lambda / mu            workload in "analysts' worth" of work
    rho = a / c                  utilisation; must be < 1 or the queue grows forever

    P(wait) = C(c, a) = (a^c / c!) / (1 - rho)
                        ---------------------------------------------
                        sum_{k=0}^{c-1} a^k / k!  +  (a^c / c!) / (1 - rho)

    mean wait            Wq = C(c, a) / (c*mu - lambda)
    P(wait > t)             = C(c, a) * exp(-(c*mu - lambda) * t)

We then check the formula with a SimPy simulation of the same queue,
and finally combine queueing with decision theory: a lower alert threshold
catches more cases but sends more alerts, so the best threshold depends on
how many analysts you have.

Time is measured in working hours (8 per day); alerts raised overnight
wait for the next shift.

Writes
------
outputs/queue_staffing.csv        Erlang C vs simulation for each team size
outputs/queue_tradeoff.csv        total cost by threshold and team size
outputs/launch_setting.csv        fixed rules vs p* vs launch setting, side by side
outputs/figures/queue_tradeoff.png

Usage:  python src/queue_sim.py
"""
import math
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import simpy

from decision import (ANALYST_HOURLY, COSTS, FRICTION, LAUNCH_K, REVIEW_HOURS, evaluate,
                      fixed_rules, p_star)

DB = Path("data/pitwall.db")
OUT = Path("outputs")
DAYS = 90                    # length of the data window
HOURS_PER_DAY = 8            # working hours per analyst per day
SLA_HOURS = 4                # target: alert picked up within 4 working hours...
SLA_TARGET = 0.90            # ...for at least 90% of alerts
MU = 1 / REVIEW_HOURS        # reviews per analyst per hour


# ----------------------------------------------------------- Erlang C maths
def erlang_c(c, lam, mu=MU):
    """Return P(wait), mean wait (hours), P(wait <= SLA) for an M/M/c queue."""
    a = lam / mu
    rho = a / c
    if rho >= 1:
        return 1.0, math.inf, 0.0                     # unstable: queue grows forever
    top = a**c / math.factorial(c) / (1 - rho)
    p_wait = top / (sum(a**k / math.factorial(k) for k in range(c)) + top)
    wq = p_wait / (c * mu - lam)
    within_sla = 1 - p_wait * math.exp(-(c * mu - lam) * SLA_HOURS)
    return p_wait, wq, within_sla


def min_analysts(lam):
    """Smallest team that meets the SLA."""
    c = max(1, math.ceil(lam / MU))
    while erlang_c(c, lam)[2] < SLA_TARGET:
        c += 1
    return c


# ----------------------------------------------------- SimPy check
def simulate(c, lam, hours=DAYS * HOURS_PER_DAY, seed=0):
    """Discrete-event simulation of the same queue. Returns mean wait, share within SLA."""
    rng = np.random.default_rng(seed)
    env = simpy.Environment()
    team = simpy.Resource(env, capacity=c)
    waits = []

    def alert(env):
        arrived = env.now
        with team.request() as req:
            yield req                                    # wait for a free analyst
            waits.append(env.now - arrived)
            yield env.timeout(rng.exponential(REVIEW_HOURS))   # review the alert

    def arrivals(env):
        while True:
            yield env.timeout(rng.exponential(1 / lam))  # Poisson arrivals
            env.process(alert(env))

    env.process(arrivals(env))
    env.run(until=hours)
    waits = np.array(waits)
    return waits.mean(), np.mean(waits <= SLA_HOURS)


def main():
    with sqlite3.connect(DB) as con:
        df = pd.read_sql("""SELECT f.*, r.p_fraud, r.p_harm, l.is_fraud, l.is_at_risk
                            FROM player_features f
                            JOIN risk_scores r USING (player_id)
                            JOIN labels l USING (player_id)""", con)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    pf, ph = df.p_fraud.to_numpy(), df.p_harm.to_numpy()
    yf, yh = df.is_fraud.to_numpy(), df.is_at_risk.to_numpy()
    cf, ch = COSTS["fraud"], COSTS["harm"]
    tf = p_star(cf["C_FP"], cf["C_FN"])
    th = p_star(ch["C_FP"], ch["C_FN"])

    # ---------------------------------------------- 1) staffing at p*
    n_alerts = int(np.sum((pf > tf) | (ph > th)))
    lam = n_alerts / (DAYS * HOURS_PER_DAY)
    print(f"At p*: {n_alerts:,} alerts in {DAYS} days = {lam:.2f} per working hour")
    print(f"Workload a = lambda/mu = {lam / MU:.2f} analysts' worth of work\n")

    rows = []
    for c in range(max(1, math.ceil(lam / MU)) - 1, math.ceil(lam / MU) + 4):
        p_wait, wq, sla = erlang_c(c, lam)
        sims = [simulate(c, lam, seed=s) for s in range(10)] if lam / (c * MU) < 1 else [(math.inf, 0.0)]
        rows.append({"analysts": c, "utilisation": lam / (c * MU), "P(wait)": p_wait,
                     "mean_wait_h (Erlang C)": wq, "mean_wait_h (SimPy)": np.mean([s[0] for s in sims]),
                     "within_SLA (Erlang C)": sla, "within_SLA (SimPy)": np.mean([s[1] for s in sims])})
    staffing = pd.DataFrame(rows)
    staffing.to_csv(OUT / "queue_staffing.csv", index=False)
    print(staffing.round(3).to_string(index=False))
    c_needed = min_analysts(lam)
    print(f"\nSmallest team meeting the SLA ({SLA_TARGET:.0%} picked up within {SLA_HOURS}h): "
          f"{c_needed} analysts\n")

    # ---------------------------------------------- 2) rules vs p* vs launch setting
    honest = (yf == 0) & (yh == 0)
    rows = []
    for policy, (flag_f, flag_h) in {
            "Fixed rules": fixed_rules(df),
            "Model @ p*": (pf > tf, ph > th),
            f"Model @ {LAUNCH_K} x p*": (pf > LAUNCH_K * tf, ph > LAUNCH_K * th)}.items():
        ef = evaluate(flag_f, yf, cf["C_FP"], cf["C_FN"])
        eh = evaluate(flag_h, yh, ch["C_FP"], ch["C_FN"])
        flagged = flag_f | flag_h
        lam_p = flagged.sum() / (DAYS * HOURS_PER_DAY)
        row = {"policy": policy, "fraud_recall": ef["recall"], "harm_recall": eh["recall"],
               "players_flagged": int(flagged.sum()),
               "false_alarms": ef["false_pos"] + eh["false_pos"],
               "honest_players_flagged": flagged[honest].mean(),
               "expected_cost": ef["expected_cost"] + eh["expected_cost"],
               "analysts_needed": min_analysts(lam_p)}
        for c in range(3, 8):
            row[f"sla_{c}_analysts"] = erlang_c(c, lam_p)[2]
        rows.append(row)
    launch = pd.DataFrame(rows)
    launch.to_csv(OUT / "launch_setting.csv", index=False)
    print(launch.round(3).T.to_string(header=False), "\n")

    # ---------------------------------------------- 3) threshold x team size
    # Scale both thresholds by k: k < 1 alerts more, k > 1 alerts less.
    # Analysts are now paid as a team (salary), so a false alarm only adds
    # customer friction here; review time is covered by the team cost.
    team_cost = ANALYST_HOURLY * HOURS_PER_DAY * DAYS            # one analyst for the period
    trade = []
    for k in np.logspace(-0.7, 1.5, 45):
        flag_f, flag_h = pf > k * tf, ph > k * th
        miss_cost = (evaluate(flag_f, yf, FRICTION, cf["C_FN"])["expected_cost"]
                     + evaluate(flag_h, yh, FRICTION, ch["C_FN"])["expected_cost"])
        lam_k = np.sum(flag_f | flag_h) / (DAYS * HOURS_PER_DAY)
        for c in range(1, 12):
            sla = erlang_c(c, lam_k)[2]
            trade.append({"k": k, "fraud_threshold": k * tf, "harm_threshold": k * th,
                          "alerts": int(np.sum(flag_f | flag_h)), "analysts": c,
                          "meets_sla": sla >= SLA_TARGET,
                          "total_cost": miss_cost + c * team_cost})
    trade = pd.DataFrame(trade)
    trade.to_csv(OUT / "queue_tradeoff.csv", index=False)

    ok = trade[trade.meets_sla]
    best = ok.loc[ok.total_cost.idxmin()]
    print(f"Best overall: {int(best.analysts)} analysts, thresholds x{best.k:.2f} "
          f"(fraud {best.fraud_threshold:.3f}, harm {best.harm_threshold:.3f}), "
          f"{int(best.alerts):,} alerts, total cost R{best.total_cost / 1e6:.2f}m")
    for c in range(2, c_needed + 2):
        sub = ok[ok.analysts == c]
        if len(sub):
            r = sub.loc[sub.total_cost.idxmin()]
            print(f"  With {c} analysts: best thresholds x{r.k:.2f}, {int(r.alerts):,} alerts, "
                  f"total cost R{r.total_cost / 1e6:.2f}m")

    # chart: total cost vs threshold for a few team sizes (only where SLA is met)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for c in sorted({2, 3, c_needed - 1, c_needed, c_needed + 2}):
        sub = trade[(trade.analysts == c)]
        y = np.where(sub.meets_sla, sub.total_cost / 1e6, np.nan)
        ax.plot(sub.k, y, label=f"{c} analysts")
    ax.axvline(1, color="grey", ls="--", lw=0.8)
    ax.text(1.03, ax.get_ylim()[1] * 0.95, "p*", color="grey")
    ax.scatter([best.k], [best.total_cost / 1e6], color="black", zorder=5, label="Best overall")
    ax.set(xscale="log", xlabel="Threshold multiplier k (left = more alerts)",
           ylabel="Total cost, R million (missed cases + false alarms + team)",
           title=f"Detection vs capacity (lines stop where the {SLA_HOURS}h SLA breaks)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "queue_tradeoff.png", dpi=150)
    print("\nSaved queue_staffing.csv, queue_tradeoff.csv and launch_setting.csv in outputs/, "
          "and outputs/figures/queue_tradeoff.png")


if __name__ == "__main__":
    main()
