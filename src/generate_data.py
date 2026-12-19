"""
generate_data.py
================
Builds a synthetic iGaming dataset with known ("planted") fraud and
gambling-harm patterns, and saves it to a SQLite database.

Because every account is synthetic, we know the true label of each player.
That lets us measure exactly how well a detection method works, which is
impossible with real data where most fraud is never confirmed.

Tables written to data/pitwall.db
---------------------------------
players       one row per account: signup time, age, province, KYC status,
              and the device / card / IP identifiers an analyst would see.
transactions  deposits, withdrawals and bonus credits (money in and out).
sessions      betting sessions: game, duration, amount staked and paid back.
labels        the ground truth (fraud type, at-risk flag, ring id).
              Kept in its own table so feature queries never "see" the answer.

Player archetypes (shares are assumptions, set in ARCHETYPES below)
-------------------------------------------------------------------
normal          casual, regular and high-roller players with no bad intent.
at_risk         players whose gambling escalates: rising deposits, late-night
                play, re-depositing straight after losses, reversed withdrawals.
bonus_abuse     deposit the minimum, claim the bonus, wager the minimum on
                low-risk games, cash out quickly, go quiet.
multi_account   rings of 3-6 accounts run by one person: shared device, card,
                IP range and payout account, opened within days of each other.
laundering      large deposits by cash-like methods, some just under the
                R50,000 cash threshold report level, very little betting,
                then a withdrawal to a different method.

Every number here is an illustrative assumption, not real operator data.

Usage:  python src/generate_data.py --players 10000 --days 90 --seed 42
"""

import argparse
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- settings
START = datetime(2025, 9, 1)

ARCHETYPES = {          # share of all players (must sum to 1)
    "normal": 0.88,
    "at_risk": 0.05,
    "bonus_abuse": 0.03,
    "multi_account": 0.025,
    "laundering": 0.015,
}

# Normal players split into three spending segments.
SEGMENTS = {  # share, typical deposit (R), deposits per week
    "casual":      (0.70, 200, 1.5),
    "regular":     (0.25, 600, 3.0),
    "high_roller": (0.05, 9000, 2.0),
}

METHODS = ["card", "eft", "ewallet", "voucher"]   # voucher = bought with cash
METHOD_P = [0.60, 0.20, 0.15, 0.05]
GAMES = {"slots": 0.955, "sports": 0.94, "live_casino": 0.985}  # average RTP
CTR_LIMIT = 49_999.99    # SA cash threshold reports apply above this amount
BONUS_CAP = 1_000        # welcome bonus: 100% match up to R1,000
WAGER_X = 5              # bonus must be wagered 5x before withdrawal
PROVINCES = ["Gauteng", "Western Cape", "KwaZulu-Natal", "Eastern Cape",
             "Free State", "Limpopo", "Mpumalanga", "North West", "Northern Cape"]
PROV_P = [0.35, 0.18, 0.17, 0.08, 0.05, 0.06, 0.05, 0.04, 0.02]


class Builder:
    """Collects rows for every table while players are simulated."""

    def __init__(self, days, seed):
        self.rng = np.random.default_rng(seed)
        self.days = days
        self.players, self.txns, self.sessions, self.labels = [], [], [], []

    # ------------------------------------------------------------- helpers
    def hex_id(self, prefix):
        return f"{prefix}_{self.rng.integers(16**10):010x}"

    def time_at(self, day, night=False):
        """A timestamp on a given day. Night play is 00:00-05:00."""
        if night:
            hour = self.rng.uniform(0, 5)
        else:  # pick an hour using the evening-heavy profile below
            hour = np.searchsorted(_HOUR_CDF, self.rng.random())
        return START + timedelta(days=float(day), hours=float(hour),
                                 minutes=float(self.rng.uniform(0, 60)))

    def add_txn(self, pid, ts, kind, amount, method, account=None, status="completed"):
        ts = max(ts, self.signup_ts + timedelta(minutes=5))   # nothing before signup
        self.txns.append((pid, ts, kind, round(float(amount), 2), method, account, status))

    def add_session(self, pid, ts, game, minutes, stake, rtp_mean, sd=0.25):
        """One betting session. Payout = stake x a random return-to-player."""
        ts = max(ts, self.signup_ts + timedelta(minutes=10))
        rtp = max(0.0, self.rng.normal(rtp_mean, sd))
        self.sessions.append((pid, ts, game, round(minutes, 1),
                              round(stake, 2), round(stake * rtp, 2)))
        return stake * rtp - stake          # player's net result

    def new_player(self, pid, signup_day, ids=None, age=None, kyc=None):
        ids = ids or {}
        self.signup_ts = START + timedelta(days=float(signup_day))
        self.players.append((
            pid, self.signup_ts,
            int(age or np.clip(self.rng.normal(34, 10), 18, 75)),
            self.rng.choice(PROVINCES, p=PROV_P),
            int(kyc if kyc is not None else self.rng.random() < 0.85),
            ids.get("device") or self.hex_id("dev"),
            ids.get("card") or self.hex_id("card"),
            ids.get("ip") or f"41.{self.rng.integers(256)}.{self.rng.integers(256)}",
        ))

    def maybe_welcome_bonus(self, pid, ts, first_deposit, p=0.6):
        if self.rng.random() < p:
            bonus = min(first_deposit, BONUS_CAP)
            self.add_txn(pid, ts + timedelta(minutes=1), "bonus", bonus, "promo")
            return bonus
        return 0

    # ---------------------------------------------------------- archetypes
    def normal(self, pid, at_risk=False):
        """Ordinary player; at_risk=True adds escalation and chasing."""
        rng = self.rng
        seg = rng.choice(list(SEGMENTS), p=[s[0] for s in SEGMENTS.values()])
        if at_risk:
            seg = "regular"
        _, typical, per_week = SEGMENTS[seg]
        signup = rng.uniform(0, self.days - 20)
        self.new_player(pid, signup)
        method = rng.choice(METHODS, p=METHOD_P)
        payout = self.hex_id("acct")
        growth = rng.uniform(0.06, 0.12) if at_risk else 0.0   # weekly escalation
        balance, first, day = 0.0, True, signup
        while True:
            week = (day - signup) / 7
            rate = per_week * (1 + growth) ** week
            day += rng.exponential(7 / rate)                   # Poisson arrivals
            if day >= self.days:
                break
            night = at_risk and rng.random() < 0.4
            ts = self.time_at(int(day), night)
            amount = typical * (1 + growth) ** week * rng.lognormal(-0.18, 0.6)
            use = method if rng.random() < 0.9 else rng.choice(METHODS)
            self.add_txn(pid, ts, "deposit", amount, use)
            balance += amount
            if first:
                balance += self.maybe_welcome_bonus(pid, ts, amount)
                first = False
            # play one to three sessions from this deposit
            for _ in range(rng.integers(1, 4)):
                if balance < 5:
                    break
                game = rng.choice(list(GAMES), p=[0.55, 0.3, 0.15])
                stake = balance * rng.uniform(1.0, 3.0)      # winnings get re-staked
                mins = rng.gamma(2, 25 if at_risk else 15)
                ts = ts + timedelta(minutes=float(mins) + 5)
                balance = max(0.0, balance + self.add_session(pid, ts, game, mins, stake, GAMES[game]))
                # chasing: lost most of it, deposit again within half an hour
                if at_risk and balance < 0.2 * amount and rng.random() < 0.5:
                    ts = ts + timedelta(minutes=float(rng.uniform(2, 30)))
                    top_up = amount * rng.uniform(0.5, 1.5)
                    self.add_txn(pid, ts, "deposit", top_up, use)
                    balance += top_up
            # cash out sometimes when ahead
            if balance > 1.5 * amount and rng.random() < 0.6:
                out = balance * rng.uniform(0.5, 1.0)
                reversed_ = rng.random() < (0.3 if at_risk else 0.03)
                w_method = "eft" if use == "voucher" else use
                self.add_txn(pid, ts + timedelta(hours=1), "withdrawal", out, w_method,
                             payout, "reversed" if reversed_ else "completed")
                if not reversed_:
                    balance -= out
        self.labels.append((pid, "at_risk" if at_risk else "normal", 0, int(at_risk), None, seg))

    def bonus_abuser(self, pid, ids=None, signup=None, ring=None, kind="bonus_abuse"):
        """Minimum deposit, take the bonus, meet wagering cheaply, cash out."""
        rng = self.rng
        signup = rng.uniform(0, self.days - 20) if signup is None else signup
        self.new_player(pid, signup, ids, kyc=rng.random() < 0.5)
        payout = (ids or {}).get("payout") or self.hex_id("acct")
        day = signup
        for cycle in range(rng.integers(1, 4)):            # welcome + reloads
            ts = self.time_at(int(day))
            dep = float(rng.choice([100, 150, 200, 250]))
            self.add_txn(pid, ts, "deposit", dep, "card")
            bonus = min(dep, BONUS_CAP)
            self.add_txn(pid, ts + timedelta(minutes=1), "bonus", bonus, "promo")
            need = WAGER_X * bonus                           # wagering requirement
            for _ in range(rng.integers(2, 5)):
                ts = ts + timedelta(minutes=float(rng.uniform(10, 120)))
                self.add_session(pid, ts, "live_casino", rng.gamma(2, 8),
                                 need / 3, GAMES["live_casino"], sd=0.05)
            out = (dep + bonus) * rng.uniform(0.85, 1.05)
            self.add_txn(pid, ts + timedelta(hours=float(rng.uniform(2, 48))),
                         "withdrawal", out, "eft", payout)
            day += rng.uniform(5, 15)
            if day >= self.days:
                break
        self.labels.append((pid, kind, 1, 0, ring, None))

    def ring(self, start_pid, ring_id, max_size=6):
        """Multi-accounting: 3-6 accounts sharing identifiers, opened close together."""
        rng = self.rng
        size = min(int(rng.integers(3, 7)), max_size)
        shared = {"device": self.hex_id("dev"), "card": self.hex_id("card"),
                  "ip": f"105.{rng.integers(256)}.{rng.integers(256)}",
                  "payout": self.hex_id("acct")}
        signup = rng.uniform(0, self.days - 25)
        for k in range(size):
            ids = {key: v for key, v in shared.items()
                   if rng.random() < {"device": .8, "card": .6, "ip": .9, "payout": .7}[key]}
            self.bonus_abuser(start_pid + k, ids, signup + rng.uniform(0, 3),
                              ring_id, "multi_account")
        return size

    def launderer(self, pid, mule_account=None):
        """Cash in, barely bet, cash out by another route."""
        rng = self.rng
        signup = rng.uniform(0, self.days - 20)
        self.new_player(pid, signup, kyc=rng.random() < 0.6)
        payout = mule_account or self.hex_id("acct")
        day = signup
        for _ in range(rng.integers(3, 11)):
            day += rng.exponential(5)
            if day >= self.days - 2:
                break
            ts = self.time_at(int(day))
            if rng.random() < 0.15:                     # structuring under the CTR level
                amount = rng.uniform(45_000, CTR_LIMIT)
            else:
                amount = rng.uniform(10_000, 40_000)
            self.add_txn(pid, ts, "deposit", amount, rng.choice(["voucher", "ewallet"], p=[.6, .4]))
            # token play: stake only 10-40% of the deposit on the lowest-edge game
            stake = amount * rng.uniform(0.1, 0.4)
            ts = ts + timedelta(minutes=float(rng.uniform(10, 90)))
            net = self.add_session(pid, ts, "live_casino", rng.gamma(2, 10), stake,
                                   GAMES["live_casino"], sd=0.05)
            self.add_txn(pid, ts + timedelta(days=float(rng.uniform(0.5, 5))),
                         "withdrawal", amount + net, "eft", payout)
        self.labels.append((pid, "laundering", 1, 0, None, None))


# Hour-of-day profile for ordinary play: quiet overnight, peak in the evening.
_h = np.array([2, 1, 1, 1, 1, 1, 2, 3, 4, 4, 4, 5, 6, 5, 5, 5, 6, 7, 9, 10, 10, 9, 6, 4], float)
_HOUR_CDF = np.cumsum(_h / _h.sum())


def build(n_players=10_000, days=90, seed=42):
    b = Builder(days, seed)
    counts = {k: int(round(v * n_players)) for k, v in ARCHETYPES.items()}
    pid, ring_id = 1, 1
    for _ in range(counts["normal"]):
        b.normal(pid); pid += 1
    for _ in range(counts["at_risk"]):
        b.normal(pid, at_risk=True); pid += 1
    for _ in range(counts["bonus_abuse"]):
        b.bonus_abuser(pid); pid += 1
    made = 0
    while made < counts["multi_account"]:
        size = b.ring(pid, ring_id, max_size=max(3, counts["multi_account"] - made))
        pid += size; made += size; ring_id += 1
    mules = [b.hex_id("acct") for _ in range(max(1, counts["laundering"] // 5))]
    for _ in range(counts["laundering"]):
        # a third of launderers pay out to a shared "mule" account
        b.launderer(pid, b.rng.choice(mules) if b.rng.random() < 0.33 else None); pid += 1

    # Households: ~3% of legit players share a device and IP with another legit player.
    # These innocent links make simple "shared device" rules raise false alarms.
    players = pd.DataFrame(b.players, columns=["player_id", "signup_ts", "age", "province",
                                               "kyc_verified", "device_id", "card_hash", "ip_subnet"])
    labels = pd.DataFrame(b.labels, columns=["player_id", "archetype", "is_fraud",
                                             "is_at_risk", "ring_id", "segment"])
    legit = labels.loc[labels.archetype == "normal", "player_id"].to_numpy()
    pairs = b.rng.choice(legit, size=(int(0.015 * len(legit)), 2), replace=False)
    idx = players.set_index("player_id")
    for a, c in pairs:
        idx.loc[c, ["device_id", "ip_subnet"]] = idx.loc[a, ["device_id", "ip_subnet"]].values
    players = idx.reset_index()
    players["signup_ts"] = players.signup_ts.dt.floor("s")

    txns = pd.DataFrame(b.txns, columns=["player_id", "ts", "txn_type", "amount",
                                         "method", "account_hash", "status"])
    txns = txns[txns.ts < START + timedelta(days=days)].sort_values("ts").reset_index(drop=True)
    txns["ts"] = txns.ts.dt.floor("s")
    txns.insert(0, "txn_id", np.arange(1, len(txns) + 1))
    sessions = pd.DataFrame(b.sessions, columns=["player_id", "start_ts", "game",
                                                 "duration_min", "stake", "payout"])
    sessions = sessions[sessions.start_ts < START + timedelta(days=days)]
    sessions = sessions.sort_values("start_ts").reset_index(drop=True)
    sessions["start_ts"] = sessions.start_ts.dt.floor("s")
    sessions.insert(0, "session_id", np.arange(1, len(sessions) + 1))
    return players, txns, sessions, labels


def save(tables, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as con:
        for name, df in tables.items():
            df.to_sql(name, con, if_exists="replace", index=False)
        con.executescript("""
            CREATE INDEX IF NOT EXISTS ix_txn_player ON transactions(player_id);
            CREATE INDEX IF NOT EXISTS ix_ses_player ON sessions(player_id);
        """)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--players", type=int, default=10_000)
    ap.add_argument("--days", type=int, default=90)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/pitwall.db")
    a = ap.parse_args()

    players, txns, sessions, labels = build(a.players, a.days, a.seed)
    save({"players": players, "transactions": txns,
          "sessions": sessions, "labels": labels}, Path(a.out))

    print(f"Saved to {a.out}")
    print(f"  players      {len(players):>8,}")
    print(f"  transactions {len(txns):>8,}")
    print(f"  sessions     {len(sessions):>8,}")
    print("\nPlayers by archetype:")
    print(labels.archetype.value_counts().to_string())


if __name__ == "__main__":
    main()
