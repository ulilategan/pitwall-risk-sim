# Power BI dashboard and DB Browser guide

A three-page Power BI dashboard on top of the simulation outputs, plus how to
explore the raw database in DB Browser for SQLite.

---

## 0. Get the data ready

Run the pipeline, then the export (from the repo folder, with `.venv` active):

```
python src/generate_data.py
python src/build_features.py
python src/model.py
python src/decision.py
python src/queue_sim.py
python src/monte_carlo.py --runs 20 --draws 200
python src/export_powerbi.py
```

This creates `data/powerbi/` with seven CSV files.

| File | One row per | Used on page |
|---|---|---|
| players_scored.csv | player | 1, 2 |
| alerts_daily.csv | day | 1 |
| threshold_curve.csv | risk type and threshold | 2 |
| decision_summary.csv | risk type and policy | 2 |
| queue_staffing.csv | team size | 3 |
| queue_tradeoff.csv | threshold multiplier and team size | 3 |
| monte_carlo_runs.csv | scenario | optional extra page |

---

## 1. DB Browser for SQLite (explore the raw data)

1. Install it from https://sqlitebrowser.org (free).
2. **Open Database Read Only** and pick `data/pitwall.db`. Read-only means you
   can't change the data by accident.
3. **Browse Data** tab: pick a table (players, transactions, sessions,
   player_features, risk_scores, alerts) to scroll through it.
4. **Execute SQL** tab: paste a query and press the play button (or Ctrl+Enter).

Queries worth showing in the interview:

```sql
-- Deposits just under the R49,999.99 cash threshold report level
SELECT player_id, ts, amount, method
FROM transactions
WHERE txn_type = 'deposit' AND amount BETWEEN 45000 AND 49999.99
ORDER BY amount DESC;

-- Devices shared by several accounts (possible multi-accounting rings)
SELECT device_id, COUNT(*) AS accounts, GROUP_CONCAT(player_id) AS players
FROM players
GROUP BY device_id
HAVING COUNT(*) >= 3
ORDER BY accounts DESC;

-- Highest-risk players with their key features
SELECT r.player_id, ROUND(r.p_fraud, 3) AS p_fraud, ROUND(r.p_harm, 3) AS p_harm,
       f.stake_to_deposit, f.night_share, f.shared_device, f.reversed_withdrawals
FROM risk_scores r JOIN player_features f USING (player_id)
ORDER BY MAX(r.p_fraud, r.p_harm) DESC
LIMIT 20;
```

**Important on Windows:** close DB Browser (or **Close Database**) before you
rerun any Python script. While it has the file open, Python can't rewrite it.

---

## 2. Load the CSVs into Power BI Desktop

1. Open Power BI Desktop, then **Home > Get data > Text/CSV**.
2. Pick `data/powerbi/players_scored.csv` and click **Load**.
3. Repeat for `alerts_daily.csv`, `threshold_curve.csv`, `decision_summary.csv`,
   `queue_staffing.csv` and `queue_tradeoff.csv`.
   (Tip: **Get data > Folder** loads them all at once, but one by one is simpler.)

**If numbers show up as text or look 1,000 times too big:** your Windows uses a
comma as the decimal sign. Go to **File > Options and settings > Options >
Current file > Regional settings**, set **Locale for import** to
**English (United States)**, then **Home > Refresh**.

**Make a Measures table** to keep things tidy: **Home > Enter data**, name it
`_Measures`, click **Load**. Create every measure below with this table selected
(**Home > New measure**), pasting one measure at a time. Afterwards you can delete
the blank column it came with.

**Format** percentages: select a measure, then **Measure tools > Format > Percentage**.
Rand values: **Currency** with the R symbol, or **Whole number**.

---

## Page 1: Risk overview

**Goal:** how many players are risky, what kind, and how alerts flow over time.

### Measures

```DAX
Total Players = COUNTROWS(players_scored)

Players Alerted =
CALCULATE(COUNTROWS(players_scored), players_scored[any_alert] = 1)

Alert Rate = DIVIDE([Players Alerted], [Total Players])

Fraud Caught % =
DIVIDE(
    CALCULATE(COUNTROWS(players_scored), players_scored[fraud_alert] = 1, players_scored[is_fraud] = 1),
    CALCULATE(COUNTROWS(players_scored), players_scored[is_fraud] = 1)
)

Harm Caught % =
DIVIDE(
    CALCULATE(COUNTROWS(players_scored), players_scored[harm_alert] = 1, players_scored[is_at_risk] = 1),
    CALCULATE(COUNTROWS(players_scored), players_scored[is_at_risk] = 1)
)

Rules Fraud Caught % =
DIVIDE(
    CALCULATE(COUNTROWS(players_scored), players_scored[rule_fraud_flag] = 1, players_scored[is_fraud] = 1),
    CALCULATE(COUNTROWS(players_scored), players_scored[is_fraud] = 1)
)

Rules Harm Caught % =
DIVIDE(
    CALCULATE(COUNTROWS(players_scored), players_scored[rule_harm_flag] = 1, players_scored[is_at_risk] = 1),
    CALCULATE(COUNTROWS(players_scored), players_scored[is_at_risk] = 1)
)

Alert Precision =
DIVIDE(
    CALCULATE(
        COUNTROWS(players_scored),
        players_scored[any_alert] = 1,
        FILTER(players_scored, players_scored[is_fraud] = 1 || players_scored[is_at_risk] = 1)
    ),
    [Players Alerted]
)
```

### Visuals

1. **Four cards** (Visualizations > Card): `Players Alerted`, `Alert Rate`,
   `Fraud Caught %`, `Harm Caught %`.
2. **Line chart, alerts over time:** X-axis `alerts_daily[date]`, Y-axis
   `fraud_alerts` and `harm_alerts`. If the date shows as Year/Quarter/Month,
   click the arrow next to `date` in the X-axis well and choose **date** (not
   Date Hierarchy).
3. **Clustered bar, model vs rules:** add a **Table** first if you like, but the
   quickest is a bar chart with `Fraud Caught %`, `Rules Fraud Caught %`,
   `Harm Caught %`, `Rules Harm Caught %` as values.
4. **Donut chart:** Legend `players_scored[risk_band]`, Values `Total Players`.
5. **Stacked bar by archetype:** Y-axis `players_scored[archetype]`, X-axis
   `Total Players`, Legend `players_scored[any_alert]`. Shows that alerts land
   mostly on the right groups, with some honest players flagged too.
6. **Slicer** on `players_scored[province]` so the panel can filter.

Note for the panel: alerts are dated to each player's first withdrawal
request (a common review trigger). That is an assumption of the export.

---

## Page 2: Decision threshold (What-if)

**Goal:** move a slider and watch alerts, missed cases and cost change, and see
that the cheapest point sits near p* = C_FP / (C_FP + C_FN).

### Create three What-if parameters

**Modeling > New parameter > Numeric range** (tick **Add slicer to this page**):

| Name | Data type | Minimum | Maximum | Increment | Default |
|---|---|---|---|---|---|
| Fraud Threshold | Decimal number | 0.001 | 0.5 | 0.001 | 0.024 |
| Missed Fraud Cost | Whole number | 5000 | 50000 | 1000 | 20000 |
| False Alarm Cost | Whole number | 100 | 2000 | 50 | 500 |

Each creates a table plus a measure called `[Fraud Threshold Value]`,
`[Missed Fraud Cost Value]` and `[False Alarm Cost Value]`. If Power BI names
them slightly differently, use the names it shows in the Data pane.

### Measures

```DAX
Fraud TP =
CALCULATE(
    COUNTROWS(players_scored),
    FILTER(players_scored,
        players_scored[p_fraud] > [Fraud Threshold Value] && players_scored[is_fraud] = 1)
)

Fraud FP =
CALCULATE(
    COUNTROWS(players_scored),
    FILTER(players_scored,
        players_scored[p_fraud] > [Fraud Threshold Value] && players_scored[is_fraud] = 0)
)

Fraud Cases = CALCULATE(COUNTROWS(players_scored), players_scored[is_fraud] = 1)

Fraud Missed = [Fraud Cases] - [Fraud TP]

Fraud Alerts = [Fraud TP] + [Fraud FP]

Fraud Recall = DIVIDE([Fraud TP], [Fraud Cases])

Fraud Precision = DIVIDE([Fraud TP], [Fraud Alerts])

Fraud Expected Cost =
[Fraud FP] * [False Alarm Cost Value] + [Fraud Missed] * [Missed Fraud Cost Value]

Optimal Threshold p* =
DIVIDE([False Alarm Cost Value], [False Alarm Cost Value] + [Missed Fraud Cost Value])

Rules Fraud FP =
CALCULATE(COUNTROWS(players_scored), players_scored[rule_fraud_flag] = 1, players_scored[is_fraud] = 0)

Rules Fraud Missed =
CALCULATE(COUNTROWS(players_scored), players_scored[rule_fraud_flag] = 0, players_scored[is_fraud] = 1)

Rules Fraud Expected Cost =
[Rules Fraud FP] * [False Alarm Cost Value] + [Rules Fraud Missed] * [Missed Fraud Cost Value]

Saving vs Rules = [Rules Fraud Expected Cost] - [Fraud Expected Cost]

Alerts per Working Hour = DIVIDE([Fraud Alerts], 90 * 8)
```

(Optional: copy the block, replace `fraud` with `harm`, `p_fraud` with `p_harm`,
`is_fraud` with `is_at_risk` and `rule_fraud_flag` with `rule_harm_flag`, and
add a `Harm Threshold` parameter.)

### Visuals

1. The three **slicers** Power BI added. Click each, then in Format set
   **Slicer settings > Style > Single value** if you prefer a single slider.
2. **Cards:** `Optimal Threshold p*`, `Fraud Alerts`, `Fraud Missed`,
   `Fraud Expected Cost`, `Rules Fraud Expected Cost`, `Saving vs Rules`.
3. **Gauge:** Value `Fraud Recall`, Minimum 0, Maximum 1.
4. **Line chart, the cost curve:** X-axis `threshold_curve[threshold]`,
   Y-axis `threshold_curve[expected_cost]`. Add a filter on this visual:
   `threshold_curve[risk]` is `fraud`. Then:
   - Make the X-axis **continuous**: Format visual > X-axis > **Type: Continuous**.
     The log scale and X-axis lines only appear once it is continuous.
     If there is no Type option, check the column in **Data view**: it must be
     **Decimal number**, not Text (see the locale tip in section 2).
   - Then set Format > X-axis > **Scale type: Log**.
   - Analytics pane (magnifying glass): **X-axis constant line** at 0.024,
     labelled "p*".
   - If your version still offers only Y-axis lines, add a **Y-axis constant
     line** at 4,190,000 labelled "Fixed rules cost" instead, and put a text
     box "p* = 0.024" on the chart. The message is the same: the model curve
     dips well below the rules line around p*.
   This curve uses the base-case costs; the cards above react to the sliders.
5. **Table** from `decision_summary`: `risk`, `policy`, `alerts`, `precision`,
   `recall`, `expected_cost`.

**Demo for the panel:** drag the threshold slider from 0.5 down towards 0.024
and watch missed cases and expected cost fall while alerts rise. Then raise the
Missed Fraud Cost slider and watch p* move.

---

## Page 3: Investigation queue

**Goal:** show how many analysts are needed before waits explode, and the
trade-off between detection and capacity.

### Optional What-if parameter

**Modeling > New parameter > Numeric range**: name `Analysts`, Whole number,
minimum 3, maximum 7, increment 1, default 5.

### Measures

```DAX
Smallest Team Meeting SLA =
CALCULATE(MIN(queue_staffing[analysts]), queue_staffing[sla_erlang] >= 0.9)

Selected Utilisation =
CALCULATE(MAX(queue_staffing[utilisation]),
    queue_staffing[analysts] = [Analysts Value])

Selected Wait (hours) =
CALCULATE(MAX(queue_staffing[wait_erlang]),
    queue_staffing[analysts] = [Analysts Value])

Selected SLA % =
CALCULATE(MAX(queue_staffing[sla_erlang]),
    queue_staffing[analysts] = [Analysts Value])

Best Total Cost =
CALCULATE(MIN(queue_tradeoff[total_cost]), queue_tradeoff[meets_sla] = TRUE())
```

If `meets_sla` loaded as text, use `queue_tradeoff[meets_sla] = "True"` instead.
With 3 analysts the queue is unstable, so its wait shows as blank or infinity.
That is the point: the queue never clears.

### Visuals

1. **Cards:** `Smallest Team Meeting SLA`, `Selected Utilisation`,
   `Selected Wait (hours)`, `Selected SLA %`, plus the `Analysts` slicer.
2. **Line chart, wait vs team size:** X-axis `queue_staffing[analysts]`
   (Don't summarize), Y-axis `wait_erlang` and `wait_simpy`. The two lines
   sitting on top of each other is the evidence that the formula and the
   simulation agree.
3. **Column chart, SLA by team size:** X-axis `analysts`, Y-axis `sla_erlang`,
   with an Analytics **Y-axis constant line** at 0.9 labelled "SLA target".
4. **Line chart, detection vs capacity:** X-axis `queue_tradeoff[k]`
   (Don't summarize, log scale), Y-axis `total_cost` (Minimum, not Sum),
   Legend `analysts`. Filter the visual to `meets_sla` = True and `analysts`
   between 2 and 7. Lines stop where the team can't keep up.

---

## Finishing touches

- **View > Themes** to pick a clean theme; use the same two colours for
  "model" and "rules" on every page.
- Give each page a one-line title that states the finding, for example
  "The model catches 98% of fraud vs 72% for fixed rules (under these assumptions)".
- Add a small text box on each page: "Synthetic data. All costs are assumptions."
- **File > Save as** `pitwall_dashboard.pbix` in a `dashboard/` folder.
  The .pbix holds a copy of the data, so it's fine to commit (a few MB).

_Guide written with Claude (AI assistant), and its page 1 and 2 measures checked against the dashboard file, December 2026._
