-- =====================================================================
-- features.sql
-- Turns raw players / transactions / sessions into ONE ROW PER PLAYER
-- of behavioural features (table: player_features).
--
-- The labels table is never used here: features must only use what an
-- analyst could see in real life, otherwise the model "cheats" (leakage).
-- Age is left out on purpose: people should not be flagged for how old they
-- are, and dropping it does not reduce the share of cases caught.
--
-- Each block below (a CTE) answers one question about the player.
-- Run with:  python src/build_features.py
-- =====================================================================

DROP TABLE IF EXISTS player_features;

CREATE TABLE player_features AS
WITH
-- The end of the observation window (latest event in the data).
data_end AS (SELECT MAX(ts) AS end_ts FROM transactions),

-- Money in: how much, how often, how big, and by which method?
dep AS (
    SELECT player_id,
           COUNT(*)                                              AS n_deposits,
           SUM(amount)                                           AS total_deposit,
           AVG(amount)                                           AS avg_deposit,
           MAX(amount)                                           AS max_deposit,
           -- deposits just under the R49,999.99 cash threshold report level
           SUM(amount BETWEEN 45000 AND 49999.99)                AS near_ctr_deposits,
           -- share of deposit value from cash-like methods
           SUM(CASE WHEN method IN ('voucher','ewallet') THEN amount ELSE 0 END)
               / SUM(amount)                                     AS cash_like_share,
           MIN(ts)                                               AS first_deposit_ts,
           COUNT(DISTINCT DATE(ts))                              AS active_days
    FROM transactions
    WHERE txn_type = 'deposit'
    GROUP BY player_id
),

-- Chasing: deposits made within 60 minutes of the previous one.
-- LAG() looks back at the player's previous deposit time.
dep_gaps AS (
    SELECT player_id,
           (JULIANDAY(ts) - JULIANDAY(LAG(ts) OVER (PARTITION BY player_id ORDER BY ts)))
               * 24 * 60                                         AS mins_since_prev
    FROM transactions
    WHERE txn_type = 'deposit'
),
chase AS (
    SELECT player_id, SUM(mins_since_prev <= 60) AS rapid_redeposits
    FROM dep_gaps
    GROUP BY player_id
),

-- Escalation: average deposit in the player's last 30 days vs first 30 days.
dep_growth AS (
    SELECT t.player_id,
           AVG(CASE WHEN JULIANDAY(t.ts) >= JULIANDAY(m.last_ts) - 30  THEN t.amount END)
         / AVG(CASE WHEN JULIANDAY(t.ts) <  JULIANDAY(m.first_ts) + 30 THEN t.amount END)
                                                                 AS deposit_growth
    FROM transactions t
    JOIN (SELECT player_id, MIN(ts) AS first_ts, MAX(ts) AS last_ts
          FROM transactions WHERE txn_type = 'deposit' GROUP BY player_id) m
      USING (player_id)
    WHERE t.txn_type = 'deposit'
    GROUP BY t.player_id
),

-- Money out: how much, how fast, cancelled, and to which method?
wd AS (
    SELECT player_id,
           COUNT(*)                                              AS n_withdrawals,
           SUM(CASE WHEN status = 'completed' THEN amount ELSE 0 END) AS total_withdrawal,
           SUM(status = 'reversed')                              AS reversed_withdrawals,
           MIN(ts)                                               AS first_withdrawal_ts
    FROM transactions
    WHERE txn_type = 'withdrawal'
    GROUP BY player_id
),

-- Did money leave by a method the player never used to pay in?
mismatch AS (
    SELECT w.player_id,
           SUM(d.method IS NULL)                                 AS method_mismatch
    FROM transactions w
    LEFT JOIN (SELECT DISTINCT player_id, method
               FROM transactions WHERE txn_type = 'deposit') d
      ON d.player_id = w.player_id AND d.method = w.method
    WHERE w.txn_type = 'withdrawal'
    GROUP BY w.player_id
),

-- Bonuses claimed.
bon AS (
    SELECT player_id, COUNT(*) AS n_bonuses, SUM(amount) AS total_bonus
    FROM transactions
    WHERE txn_type = 'bonus'
    GROUP BY player_id
),

-- Betting behaviour.
ses AS (
    SELECT player_id,
           COUNT(*)                                              AS n_sessions,
           SUM(stake)                                            AS total_stake,
           1 - SUM(payout) / NULLIF(SUM(stake), 0)               AS hold_rate,
           AVG(duration_min)                                     AS avg_session_min,
           AVG(CAST(STRFTIME('%H', start_ts) AS INTEGER) < 5)    AS night_share,
           SUM(CASE WHEN game = 'live_casino' THEN stake ELSE 0 END)
               / NULLIF(SUM(stake), 0)                           AS low_edge_share
    FROM sessions
    GROUP BY player_id
),

-- Shared identifiers: how many OTHER accounts use the same device, card or
-- IP range? A window function counts accounts per identifier without
-- collapsing rows; "- 1" removes the player themself.
shared AS (
    SELECT player_id,
           COUNT(*) OVER (PARTITION BY device_id) - 1           AS shared_device,
           COUNT(*) OVER (PARTITION BY card_hash) - 1           AS shared_card,
           COUNT(*) OVER (PARTITION BY ip_subnet) - 1           AS shared_ip
    FROM players
),
-- Same idea for the bank account that withdrawals are paid into.
acct_players AS (
    SELECT DISTINCT player_id, account_hash
    FROM transactions
    WHERE txn_type = 'withdrawal' AND account_hash IS NOT NULL
),
acct AS (
    SELECT a.player_id, MAX(c.n) AS shared_payout
    FROM acct_players a
    JOIN (SELECT account_hash, COUNT(*) - 1 AS n FROM acct_players GROUP BY account_hash) c
      USING (account_hash)
    GROUP BY a.player_id
)

SELECT
    p.player_id,
    p.kyc_verified,
    JULIANDAY(data_end.end_ts) - JULIANDAY(p.signup_ts)          AS tenure_days,
    COALESCE(dep.n_deposits, 0)                                  AS n_deposits,
    COALESCE(dep.total_deposit, 0)                               AS total_deposit,
    COALESCE(dep.avg_deposit, 0)                                 AS avg_deposit,
    COALESCE(dep.max_deposit, 0)                                 AS max_deposit,
    COALESCE(dep.near_ctr_deposits, 0)                           AS near_ctr_deposits,
    COALESCE(dep.cash_like_share, 0)                             AS cash_like_share,
    COALESCE(dep.active_days, 0)                                 AS active_days,
    COALESCE(chase.rapid_redeposits, 0)                          AS rapid_redeposits,
    COALESCE(dep_growth.deposit_growth, 1)                       AS deposit_growth,
    COALESCE(wd.n_withdrawals, 0)                                AS n_withdrawals,
    COALESCE(wd.total_withdrawal, 0)                             AS total_withdrawal,
    COALESCE(wd.reversed_withdrawals, 0)                         AS reversed_withdrawals,
    COALESCE(wd.total_withdrawal / NULLIF(dep.total_deposit, 0), 0) AS withdraw_ratio,
    -- hours from first deposit to first withdrawal (999 = never withdrew)
    COALESCE((JULIANDAY(wd.first_withdrawal_ts) - JULIANDAY(dep.first_deposit_ts)) * 24, 999)
                                                                 AS hours_to_first_withdrawal,
    COALESCE(mismatch.method_mismatch, 0)                        AS method_mismatch,
    COALESCE(bon.n_bonuses, 0)                                   AS n_bonuses,
    COALESCE(bon.total_bonus / NULLIF(dep.total_deposit, 0), 0)  AS bonus_to_deposit,
    COALESCE(ses.n_sessions, 0)                                  AS n_sessions,
    -- turnover: how many times deposits were staked (low = money not really gambled)
    COALESCE(ses.total_stake / NULLIF(dep.total_deposit, 0), 0)  AS stake_to_deposit,
    COALESCE(ses.hold_rate, 0)                                   AS hold_rate,
    COALESCE(ses.avg_session_min, 0)                             AS avg_session_min,
    COALESCE(ses.night_share, 0)                                 AS night_share,
    COALESCE(ses.low_edge_share, 0)                              AS low_edge_share,
    shared.shared_device,
    shared.shared_card,
    shared.shared_ip,
    COALESCE(acct.shared_payout, 0)                              AS shared_payout
FROM players p
LEFT JOIN dep        USING (player_id)
LEFT JOIN chase      USING (player_id)
LEFT JOIN dep_growth USING (player_id)
LEFT JOIN wd         USING (player_id)
LEFT JOIN mismatch   USING (player_id)
LEFT JOIN bon        USING (player_id)
LEFT JOIN ses        USING (player_id)
LEFT JOIN acct       USING (player_id)
JOIN shared          USING (player_id)
CROSS JOIN data_end;
