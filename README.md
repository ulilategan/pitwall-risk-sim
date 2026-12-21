# Pit Wall: risk-scored alerts for fraud and player harm

A simulation study for an iGaming operator's financial crime and responsible
gaming team. It asks one question:

> Does a calibrated risk model with a decision-theory alert threshold catch
> more fraud and more at-risk players than fixed rules, at lower total cost,
> **without overloading the investigation team**?

Under the assumptions in this repo, the answer is yes, in every one of 4,020
simulated scenarios. The size of the benefit depends mostly on business cost
assumptions, which are all stated below and easy to change.

All data is synthetic. No real customer or company data is used.

- **[Live demo](https://ulilategan.github.io/pitwall-risk-sim/)**: move the threshold, costs and team size in your browser
- [Case study](docs/CASE_STUDY.md): the problem, the idea, benefits and risks
- [Sources](docs/SOURCES.md): where each figure comes from, and which are assumptions
- [Power BI guide](docs/POWERBI.md): how to build the dashboard from the exported data

---

## The pipeline

```
generate_data.py   ->  data/pitwall.db   players, transactions, sessions, labels
sql/features.sql   ->  player_features   30 behavioural features per player (SQL)
model.py           ->  risk_scores       p_fraud and p_harm (logistic regression)
decision.py        ->  alerts            threshold p* = C_FP / (C_FP + C_FN) vs fixed rules
queue_sim.py       ->  staffing          M/M/c queue: Erlang C, checked with SimPy
monte_carlo.py     ->  intervals         20 datasets x 201 cost scenarios
```

## How to run

```
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python src/generate_data.py --players 10000 --days 90 --seed 42
python src/build_features.py
python src/model.py
python src/decision.py
python src/queue_sim.py
python src/monte_carlo.py --runs 20 --draws 200     # about 5-10 minutes
```

Charts are saved to `outputs/figures/`, tables to `outputs/`.

---

## 1. Synthetic data (`src/generate_data.py`)

10,000 players over 90 days, with known ("planted") behaviour so every method
can be scored exactly.

| Group | Share | How it shows up |
|---|---|---|
| Normal | 88% | Casual, regular and high-roller play; many drift away over time |
| At-risk gambling | 5% | Rising deposits, night play, re-depositing after losses, cancelled withdrawals |
| Bonus abuse | 3% | Small deposit, take bonus, wager the minimum on low-edge games, cash out |
| Multi-accounting | 2.5% | Rings of 3-6 accounts sharing device, card, IP range and payout account |
| Money laundering | 1.5% | Large voucher/e-wallet deposits (some just under the R49,999.99 cash threshold), little betting, EFT withdrawal |

Realism built in on purpose: honest households share devices, honest "promo
hunters" look like bonus abusers, some high rollers deposit near the cash
threshold, and about 30% of fraudsters add normal-looking play as cover.
The first version of the data was too clean (ROC AUC 1.00), so it was made
harder before any results were trusted.

Deposits arrive as a Poisson process (exponential gaps), amounts are
lognormal, and at-risk escalation compounds weekly.

## 2. Features in SQL (`sql/features.sql`)

One row per player, built only from what an analyst could see (the `labels`
table is never used, to avoid leakage). Uses CTEs, `LAG()` for time between
deposits, and `COUNT(*) OVER (PARTITION BY ...)` to count accounts sharing an
identifier. Rewriting a join as a window function cut runtime from 33s to 3s.

## 3. Risk model (`src/model.py`)

Two logistic regressions: `p_fraud` and `p_harm`.
log(1+x) on skewed money features, standardisation, near-duplicate features
removed (|r| > 0.9). 70/30 stratified split for testing, and 5-fold
out-of-fold scores for every player. Classes are not reweighted so the
probabilities stay calibrated.

| | Test ROC AUC | Average precision |
|---|---|---|
| Fraud | 0.99 | 0.95 |
| Harm | 0.94 | 0.72 |

Real-world performance would be lower: synthetic patterns are cleaner than real ones.

## 4. When to alert (`src/decision.py`)

Alert when the expected cost of missing a case is larger than the expected
cost of a false alarm:

    p * C_FN > (1 - p) * C_FP      =>      p > p* = C_FP / (C_FP + C_FN)

With C_FP = R500 (review time + customer friction) and C_FN = R20,000 (fraud)
or R15,000 (harm), p* is 0.024 and 0.032. The cost curve shows the cheapest
threshold found in the data sits close to the theoretical p*.

| Policy | Fraud caught | Harm caught | Expected cost (fraud + harm) |
|---|---|---|---|
| Fixed rules | 72% | 61% | R7.73m |
| Model at 0.5 | 83% | 48% | R6.41m |
| Model at p* | 97% | 89% | R2.45m |

A good model with the default 0.5 cut-off is worse than fixed rules for harm.
The threshold is a business decision, not a technical default.

## 5. Can the team cope? (`src/queue_sim.py`)

At p*, about 4.9 alerts arrive per working hour; each review takes 45 minutes
on average. Modelled as an M/M/c queue (Erlang C), checked by SimPy simulation.

| Analysts | Utilisation | Picked up within 4h |
|---|---|---|
| 3 | 122% | queue grows without limit |
| 4 | 92% | 86% |
| 5 | 73% | 100% |

5 analysts meet the SLA (90% of alerts picked up within 4 working hours).
Combining detection cost and team cost, 3 to 5 analysts give a similar total
cost (R2.89m-R2.97m per quarter); a smaller team must raise the threshold and
accept more missed cases. An alert system that fires faster than the team can
investigate only builds a backlog.

## 6. How robust is it? (`src/monte_carlo.py`)

20 freshly generated datasets x 201 cost scenarios (costs drawn from ranges
such as R10k-R40k per missed fraud case and 30-60 minutes per review).

| Metric | Median | 90% interval |
|---|---|---|
| Model beats fixed rules | 100% of scenarios | |
| Cost saving vs fixed rules (per quarter, 10k players) | R6.6m | R3.8m - R9.7m |
| Fraud caught: model / rules | 98% / 73% | 96-99% / 71-76% |
| Harm caught: model / rules | 90% / 60% | 82-95% / 57-63% |
| Analysts needed for SLA | 5 | 3 - 6 |

Data randomness alone moves the saving only from R4.8m to R5.6m; the wider
range comes from the cost assumptions. The direction of the result is robust;
the rand value depends on the business inputs.

---

## Key assumptions

| Assumption | Value | Where |
|---|---|---|
| Analyst cost | R400 per hour | `decision.py` |
| Review time | 45 minutes | `decision.py` |
| Customer friction per false alarm | R200 | `decision.py` |
| Cost of a missed fraud case | R20,000 | `decision.py` |
| Cost of a missed harm case | R15,000 | `decision.py` |
| SLA | 90% picked up within 4 working hours | `queue_sim.py` |
| Player mix and behaviour | see table in section 1 | `generate_data.py` |

## Limitations

- Synthetic data: real fraud is messier, rarer to confirm, and adapts to controls.
- Labels are perfect here; in practice they come from investigations and are incomplete.
- Logistic regression was chosen for explainability; tree models may score higher.
- The queue assumes random arrivals and one review per alert, with no priority lanes.
- Costs are illustrative and should be replaced with the operator's own figures.

## How this was built

I built this with Claude Code, an AI assistant, as a pair programmer. It
helped propose the methods, write and debug the code, and explain the maths
behind each step. I chose the direction of the project, ran every step on my
own machine, checked the results, and reviewed and committed each file
myself. I can explain how every part works and why each choice was made.
