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
        if at_risk:  # harm can happen in any segment, slightly more among heavier players
            seg = rng.choice(list(SEGMENTS), p=[0.5, 0.4, 0.1])
        _, typical, per_week = SEGMENTS[seg]
        typical *= rng.lognormal(0, 0.4)       # personal spending level
        per_week *= rng.lognormal(0, 0.5)      # personal play frequency
        signup = rng.uniform(0, self.days - 20)
        self.new_player(pid, signup)
        method = rng.choice(METHODS, p=METHOD_P)
        payout = self.hex_id("acct")
        # Personal habits vary from player to player, so the groups overlap:
        # some healthy players play late or long, some at-risk players only a bit.
        if at_risk:
            growth = rng.uniform(0.0, 0.12)      # weekly escalation
            night_p = rng.uniform(0.05, 0.5)     # chance a deposit is made 00:00-05:00
            session_scale = rng.uniform(12, 30)  # typical session length (minutes / 2)
            chase_p = rng.uniform(0.1, 0.6)      # chance of topping up straight after a loss
            reverse_p = rng.uniform(0.05, 0.35)  # chance of cancelling a withdrawal
        else:
            growth = 0.0
            night_p = rng.beta(1, 15)            # mostly near 0, a few night owls
            session_scale = rng.uniform(6, 25)
            chase_p = rng.beta(1, 20)
            reverse_p = rng.beta(1, 25)
        game_mix = rng.dirichlet([5.5, 3, 1.5])  # personal taste: slots, sports, live
        reload_p = rng.choice([0.05, 0.6], p=[0.9, 0.1])  # 10% are keen promo users
        # many players drift away: each has a random "last day", mean 45 days after signup
        stop_day = signup + (rng.exponential(45) if not at_risk else self.days)
        if not at_risk and rng.random() < 0.05:
            # "Promo hunters": honest players who chase offers, stake small on
            # low-edge games and cash out early. They look a lot like bonus
            # abusers, which is exactly why rules struggle with this group.
            typical, reload_p = rng.uniform(100, 300), 0.8
            game_mix = rng.dirichlet([1, 3, 6])
            stop_day = signup + rng.exponential(20)
        balance, first, day = 0.0, True, signup
        while True:
            week = (day - signup) / 7
            rate = per_week * (1 + growth) ** week
            day += rng.exponential(7 / rate)                   # Poisson arrivals
            if day >= min(self.days, stop_day):
                break
            night = rng.random() < night_p
            ts = self.time_at(int(day), night)
            amount = typical * (1 + growth) ** week * rng.lognormal(-0.18, 0.6)
            use = method if rng.random() < 0.9 else rng.choice(METHODS)
            self.add_txn(pid, ts, "deposit", amount, use)
            balance += amount
            if first:
                balance += self.maybe_welcome_bonus(pid, ts, amount)
                first = False
            elif rng.random() < reload_p:               # reload bonus: 50% match
                bonus = min(0.5 * amount, BONUS_CAP)
                self.add_txn(pid, ts + timedelta(minutes=1), "bonus", bonus, "promo")
                balance += bonus
            # play one to three sessions from this deposit
            for _ in range(rng.integers(1, 4)):
                if balance < 5:
                    break
                game = rng.choice(list(GAMES), p=game_mix)
                stake = balance * rng.uniform(1.0, 3.0)      # winnings get re-staked
                mins = rng.gamma(2, session_scale)
                ts = ts + timedelta(minutes=float(mins) + 5)
                balance = max(0.0, balance + self.add_session(pid, ts, game, mins, stake, GAMES[game]))
                # chasing: lost most of it, deposit again within half an hour
                if balance < 0.2 * amount and rng.random() < chase_p:
                    ts = ts + timedelta(minutes=float(rng.uniform(2, 30)))
                    top_up = amount * rng.uniform(0.5, 1.5)
                    self.add_txn(pid, ts, "deposit", top_up, use)
                    balance += top_up
            # cash out sometimes when ahead
            cash_out_at = 1.1 if reload_p > 0.7 else 1.5    # promo hunters bank wins quickly
            if balance > cash_out_at * amount and rng.random() < 0.6:
                out = balance * rng.uniform(0.5, 1.0)
                reversed_ = rng.random() < reverse_p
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
        method = rng.choice(["card", "eft", "ewallet"], p=[0.6, 0.25, 0.15])
        w_method = "eft" if rng.random() < 0.7 else method
        safe_game = rng.choice(["live_casino", "sports"], p=[0.65, 0.35])
        day = signup
        for cycle in range(rng.integers(1, 4)):            # welcome + reloads
            ts = self.time_at(int(day))
            dep = float(rng.choice([100, 150, 200, 250, 300, 500]))
            self.add_txn(pid, ts, "deposit", dep, method)
            bonus = min(dep * rng.choice([1.0, 0.5], p=[0.6, 0.4]), BONUS_CAP)  # 100% or 50% offers
            self.add_txn(pid, ts + timedelta(minutes=1), "bonus", bonus, "promo")
            need = WAGER_X * bonus                           # wagering requirement
            net = 0.0
            n_ses = int(rng.integers(2, 7))
            for _ in range(n_ses):
                ts = ts + timedelta(minutes=float(rng.uniform(10, 240)))
                game = safe_game if rng.random() < 0.8 else "slots"   # some cover play
                net += self.add_session(pid, ts, game, rng.gamma(2, 10),
                                        need * rng.uniform(1.0, 1.6) / n_ses, GAMES[game], sd=0.15)
            out = max(0.0, dep + bonus + net) * rng.uniform(0.8, 1.0)   # not every attempt pays
            if out < 20:
                day += rng.uniform(5, 15)
                continue
            self.add_txn(pid, ts + timedelta(hours=float(rng.uniform(2, 96))),
                         "withdrawal", out, w_method, payout)
            day += rng.uniform(5, 15)
            if day >= self.days:
                break
        if rng.random() < 0.3:
            self.cover_play(pid, day, method)
        self.labels.append((pid, kind, 1, 0, ring, None))

    def cover_play(self, pid, day, method):
        """Careful fraudsters (about 30%) add ordinary-looking deposits and slots
        play so their account resembles a normal customer's. This makes them
        genuinely hard to catch, as in real life."""
        rng = self.rng
        for _ in range(rng.integers(3, 15)):
            day += rng.exponential(4)
            if day >= self.days:
                break
            ts = self.time_at(int(day))
            amount = rng.lognormal(np.log(250), 0.6)
            self.add_txn(pid, ts, "deposit", amount, method)
            game = rng.choice(list(GAMES), p=[0.6, 0.3, 0.1])
            self.add_session(pid, ts + timedelta(minutes=5), game, rng.gamma(2, 15),
                             amount * rng.uniform(1.5, 4), GAMES[game])

    def ring(self, start_pid, ring_id, max_size=6):
        """Multi-accounting: 3-6 accounts sharing identifiers, opened close together."""
        rng = self.rng
        size = max(1, min(int(rng.integers(3, 7)), max_size))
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
        # sophistication varies: careful launderers bet more and mix methods
        turnover = rng.uniform(0.1, 1.2)
        in_methods, in_p = ["voucher", "ewallet", "card"], rng.dirichlet([3, 2, 1])
        out_method = "eft" if rng.random() < 0.75 else None   # None = same as deposit
        size = rng.choice([1.0, 0.4], p=[0.6, 0.4])           # some keep deposits smaller
        day = signup
        for _ in range(rng.integers(3, 11)):
            day += rng.exponential(5)
            if day >= self.days - 2:
                break
            ts = self.time_at(int(day))
            if rng.random() < 0.15:                     # structuring under the CTR level
                amount = rng.uniform(45_000, CTR_LIMIT)
            else:
                amount = rng.uniform(10_000, 40_000) * size
            m = rng.choice(in_methods, p=in_p)
            self.add_txn(pid, ts, "deposit", amount, m)
            # token play: stake only a fraction of the deposit, mostly on the lowest-edge game
            stake = amount * turnover * rng.uniform(0.7, 1.3)
            ts = ts + timedelta(minutes=float(rng.uniform(10, 90)))
            game = "live_casino" if rng.random() < 0.7 else rng.choice(["sports", "slots"])
            net = self.add_session(pid, ts, game, rng.gamma(2, 12), stake, GAMES[game], sd=0.08)
            out = "eft" if m == "voucher" else (out_method or m)
            self.add_txn(pid, ts + timedelta(days=float(rng.uniform(0.5, 7))),
                         "withdrawal", max(0.0, amount + net), out, payout)
        if rng.random() < 0.3:
            self.cover_play(pid, signup, in_methods[int(np.argmax(in_p))])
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
        size = b.ring(pid, ring_id, max_size=counts["multi_account"] - made)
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