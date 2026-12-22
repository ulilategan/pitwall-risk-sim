# Pit Wall: case study answers

Answers to the Super Group Graduate Programme case study questions, built from
the Pit Wall simulation in this repo. Bracketed numbers such as [[13]](SOURCES.md#s13) refer to
rows in [SOURCES.md](SOURCES.md). Figures marked *(illustrative)* have no public
source. They are inputs to the simulation, the Monte Carlo ranges cover them,
and an operator would replace them with its own numbers.

All results come from synthetic data. No real customer or company data is used.

---

## The opportunity

Most iGaming operators flag fraud and at-risk players with fixed rules, such as
"deposits over R X" or "more than N accounts on one device." Rules are easy to
explain, but they miss cases that fall just under a threshold. They also fire
many false alarms on honest players like high rollers and promo hunters. In
transaction monitoring generally, over 90% of rule-based alerts are false
positives [[1]](SOURCES.md#s1). Rules also take no account of how many cases the investigation
team can actually handle.

I chose this because it sits where the business, the customer and the regulator
all meet:

- Fraud and money laundering cost money directly, and FATF flags online gambling
  platforms and payment channels as an emerging laundering risk [[10]](SOURCES.md#s10).
- Missed signs of gambling harm are a responsible gaming and licensing risk.
  Problem gambling affects 15.8% of online casino and slots gamblers globally
  [[2]](SOURCES.md#s2), and South Africa's 2023 national survey found much higher rates among
  gamblers [[3]](SOURCES.md#s3).
- A flood of bad alerts wastes analyst time and annoys good customers.

In my simulation, fixed rules caught only 72% of fraud and 61% of at-risk
players.

## The idea

Pit Wall replaces fixed rules with a risk-scored alert system that has three
parts.

1. **Score.** SQL builds 29 behavioural features per player, such as time
   between deposits, night play, re-depositing after losses, cancelled
   withdrawals, and accounts sharing a device, card or IP. The harm features
   follow indicators set out by the UK Gambling Commission and the research
   literature [[5]](SOURCES.md#s5), [[6]](SOURCES.md#s6), [[7]](SOURCES.md#s7). Two logistic regression models then give every player a
   calibrated probability of fraud (p_fraud) and of harm (p_harm). Machine
   learning on account data has been shown to flag at-risk players [[8]](SOURCES.md#s8). I chose
   logistic regression so the model can be explained to an investigator or
   regulator [[15]](SOURCES.md#s15), [[16]](SOURCES.md#s16).
2. **Decide.** Instead of the default 0.5 cut-off, the alert threshold comes
   from decision theory. The system alerts when the expected cost of missing a case is
   higher than the expected cost of a false alarm:
   p* = C_FP / (C_FP + C_FN) [[13]](SOURCES.md#s13). With a false alarm costing about R500 and a
   missed fraud case about R20,000 *(illustrative)*, the threshold is roughly
   2.4%.
3. **Staff.** A queueing model (Erlang C [[14]](SOURCES.md#s14), checked by simulation) works out
   how many analysts are needed so that 90% of alerts are picked up within 4
   working hours *(illustrative SLA)*. Alert volume and team capacity are
   planned together.

A Power BI dashboard shows the alerts, trends, costs and queue health to the
fraud and compliance teams (see [POWERBI.md](POWERBI.md)). An
[Excel workbook](../excel/pitwall_cost_staffing.xlsx) lets a fraud or finance
manager change the cost assumptions and see the alert threshold, false alarms and
team size update, with no code needed.

On laundering, the simulated launderers make large voucher and e-wallet
deposits, play very little and withdraw by EFT, a pattern the FIC lists as an
indicator [[10]](SOURCES.md#s10). Some deposits sit just under the R49,999.99 cash threshold
report amount [[11]](SOURCES.md#s11). Card, EFT and e-wallet deposits are not cash, so these
near-threshold deposits don't trigger a cash report on their own. Pit Wall
treats them as a sign of possible structuring, one feature among many.

## Benefits

- **The business:** at my base costs, expected quarterly cost fell from R7.74m
  with fixed rules to R2.41m per 10,000 players. Across all 4,020 cost and data
  scenarios the median saving was R6.7m, or R6.4m at twice p*. These rand figures depend on the
  illustrative cost inputs below.
- **Fraud and compliance teams:** at p* they catch 98% of fraud instead of 72%,
  but need five analysts. At twice p* they still catch 96% with three analysts,
  the same as the rules need, and 1,361 false alarms instead of 1,862.
- **Customers:** more at-risk players are found: 90% at p*, or 84% at twice p*,
  instead of 61%, so more can be offered support. At twice p*, 15% of normal
  players are flagged, against 18% for the rules (27% at p*).
- **Regulators and the community:** better anti-money-laundering detection and
  better-documented responsible gaming, with a model simple enough to explain
  [[15]](SOURCES.md#s15), [[16]](SOURCES.md#s16).

## Implementation

1. **Pilot on history.** Run the SQL features and models on past data where the
   outcomes are known, and compare the results with the current rules.
2. **Replace my figures with real ones.** Get the actual cost of a missed case,
   review time and analyst cost from finance and compliance, enter them in the
   Excel workbook, and recalculate the threshold and team size.
3. **Shadow mode.** Score live players alongside the existing rules for a few
   months without acting on the scores, and compare which cases each approach
   catches.
4. **Gradual rollout.** Send model alerts to a subset of analysts, track
   precision, catch rate and time to pick up, and size the team using the queue
   model. Start at twice p*, where three analysts meet the pickup target.
5. **Monitor and retrain.** A Power BI dashboard tracks score drift and alert
   volumes, investigator outcomes feed back as new labels, and the model is
   retrained regularly [[17]](SOURCES.md#s17).

This uses the tools in the role description: SQL for the features, Python for
the models and simulation, Power BI for reporting, Excel so the business can test
its own costs, and statistics throughout.

## Challenges and risks

- **Real data is messier than synthetic data.** I tested this by making my data
  harder, with cover play, shared household devices and near-threshold high
  rollers, after the first version scored a suspicious AUC of 1.00. Expect lower
  real-world accuracy, and validate in shadow mode before going live.
- **Incomplete labels.** Real cases are only confirmed when someone investigates
  them. Investigation outcomes need to be logged consistently so the model can
  learn.
- **Fraudsters adapt.** Monitor drift, retrain often [[17]](SOURCES.md#s17), and keep some rules
  for known patterns.
- **Too many alerts.** At p* the model raises more false alarms than the rules.
  At twice p* it raised fewer in all 20 simulated datasets at my base costs, and
  in 70% of scenarios once costs vary too.
- **Timing is untested.** Each player is scored on the full 90 days, so I don't
  claim that cases are caught earlier. Shadow mode would measure that.
- **Uncertain cost inputs.** A Monte Carlo test over 4,020 scenarios showed the
  model beat fixed rules in 100% of them. The rand value of the saving depends
  on the cost assumptions, but the direction of the result does not.
- **Team capacity.** If too few analysts are available, the threshold has to
  rise. The queue model shows the trade-off openly so that it's a deliberate
  business decision. Erlang C assumes random arrivals and service times, so
  real queues should be checked against it [[14]](SOURCES.md#s14).
- **Trust and explainability.** Logistic regression shows how much each
  behaviour adds to a score. Age is left out of the model, and dropping it did not
  reduce the share of cases caught. That supports investigators, audits and POPIA obligations,
  including the right to object to decisions made solely by automated
  profiling [[15]](SOURCES.md#s15), and keeps an analyst in the loop for every action.

## Why it matters

It turns financial crime monitoring from "flag whatever crosses a line" into
"flag what's worth the team's time." The key insight is that the threshold is a
business decision, not a technical default. A good model at the default 0.5
cut-off caught fewer at-risk players than the old rules did. Getting this right
means less money lost to fraud and laundering, more vulnerable players
helped, fewer honest customers flagged, and an investigation team that can keep
up. That protects customers, the business's licence and its reputation.

---

## Which figures are illustrative

| Figure | Used for | Status |
|---|---|---|
| Bonus abuse 3%, multi-accounting 2.5%, laundering 1.5% of players | Synthetic player mix | Illustrative [[9]](SOURCES.md#s9), [[10]](SOURCES.md#s10) |
| At-risk players 5% | Synthetic player mix | Plausible [[2]](SOURCES.md#s2), [[3]](SOURCES.md#s3), [[4]](SOURCES.md#s4) |
| R20,000 missed fraud case, R15,000 missed harm case | C_FN in p* | Illustrative |
| R500 false alarm (analyst time plus R200 customer friction) | C_FP in p* | Illustrative; analyst rate on the high side [[12]](SOURCES.md#s12) |
| 45-minute review, 90% picked up within 4 working hours | Queue model | Illustrative |
| R49,999.99 cash threshold | Near-threshold deposit feature | Backed [[11]](SOURCES.md#s11) |
| p* = C_FP / (C_FP + C_FN) | Alert threshold | Backed [[13]](SOURCES.md#s13) |
| Erlang C | Staffing | Backed [[14]](SOURCES.md#s14) |
