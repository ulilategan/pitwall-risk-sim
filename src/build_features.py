"""
build_features.py
Runs sql/features.sql against data/pitwall.db and prints a quick summary.

Usage:  python src/build_features.py
"""
import sqlite3
from pathlib import Path

import pandas as pd

DB = Path("data/pitwall.db")
SQL = Path("sql/features.sql")

with sqlite3.connect(DB) as con:
    con.executescript(SQL.read_text())
    feats = pd.read_sql("SELECT * FROM player_features", con)

print(f"player_features: {len(feats):,} players x {feats.shape[1] - 1} features")
print(feats.describe().T[["mean", "50%", "max"]].round(2).to_string())
