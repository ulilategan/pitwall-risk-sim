"""
model.py
========
Trains two logistic regression models on the SQL features:

    p_fraud  probability the player is a fraudster
             (bonus abuse, multi-accounting or laundering)
    p_harm   probability the player is an at-risk gambler

How it avoids fooling itself
----------------------------
1. Hold-out test set: 30% of players are hidden during training and used
   only to report accuracy (ROC AUC, precision-recall).
2. Out-of-fold scores: every player's final score comes from a model that
   never saw that player (5-fold cross-validation). These scores feed the
   decision and queue steps, so they behave like scores on new customers.
3. No class weighting: we keep the model's probabilities honest
   (calibrated), because the decision step multiplies them by money.

Writes
------
data/pitwall.db  table risk_scores (player_id, p_fraud, p_harm, is_test)
outputs/figures/roc_pr.png, calibration.png
outputs/coefficients.csv   which features push risk up or down

Usage:  python src/model.py
"""
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                    # save figures without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

DB = Path("data/pitwall.db")
FIG = Path("outputs/figures")
SEED = 42

# Money and count features are very skewed (a few huge values), so we use
# log(1 + x) to stop one high roller dominating the fit.
SKEWED = ["n_deposits", "total_deposit", "avg_deposit", "max_deposit", "active_days",
          "n_withdrawals", "total_withdrawal", "hours_to_first_withdrawal",
          "n_sessions", "stake_to_deposit", "avg_session_min", "rapid_redeposits",
          "reversed_withdrawals", "method_mismatch", "near_ctr_deposits",
          "shared_device", "shared_card", "shared_ip", "shared_payout"]

TARGETS = {"p_fraud": "is_fraud", "p_harm": "is_at_risk"}


def load():
    with sqlite3.connect(DB) as con:
        df = pd.read_sql("""SELECT f.*, l.is_fraud, l.is_at_risk
                            FROM player_features f JOIN labels l USING (player_id)""", con)
    features = [c for c in df.columns if c not in ("player_id", "is_fraud", "is_at_risk")]
    return df, drop_near_duplicates(df, features)


def drop_near_duplicates(df, features, limit=0.9):
    """Remove features that are almost copies of another (|correlation| > limit).
    Near-duplicates (e.g. number of deposits vs number of active days) make
    logistic regression coefficients unstable and hard to explain."""
    X = df[features].astype(float).copy()
    for c in SKEWED:
        if c in X:
            X[c] = np.log1p(X[c].clip(lower=0))
    corr = X.corr().abs()
    keep = []
    for f in features:
        twin = next((k for k in keep if corr.loc[f, k] > limit), None)
        if twin:
            print(f"  dropping {f} (correlation {corr.loc[f, twin]:.2f} with {twin})")
        else:
            keep.append(f)
    return keep


def make_model(features):
    """log-transform skewed columns -> standardise -> logistic regression."""
    skew_idx = [features.index(c) for c in SKEWED if c in features]

    def log_skewed(X):
        X = np.array(X, dtype=float, copy=True)
        X[:, skew_idx] = np.log1p(np.clip(X[:, skew_idx], 0, None))
        return X

    return make_pipeline(FunctionTransformer(log_skewed),
                         StandardScaler(),
                         LogisticRegression(max_iter=2000))


def main():
    df, features = load()
    X = df[features].to_numpy()
    FIG.mkdir(parents=True, exist_ok=True)

    # one split for both models, stratified so each part has the same fraud rate
    idx_train, idx_test = train_test_split(np.arange(len(df)), test_size=0.3,
                                           random_state=SEED, stratify=df.is_fraud)
    scores = pd.DataFrame({"player_id": df.player_id, "is_test": 0})
    scores.loc[idx_test, "is_test"] = 1

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11, 4.5))
    fig_cal, ax_cal = plt.subplots(figsize=(5.5, 4.5))
    coefs = []

    for score_name, target in TARGETS.items():
        y = df[target].to_numpy()

        # 1) hold-out evaluation
        model = make_model(features).fit(X[idx_train], y[idx_train])
        p_test = model.predict_proba(X[idx_test])[:, 1]
        auc = roc_auc_score(y[idx_test], p_test)
        ap = average_precision_score(y[idx_test], p_test)
        print(f"{score_name}: base rate {y.mean():.1%} | test ROC AUC {auc:.3f} | "
              f"average precision {ap:.3f}")

        fpr, tpr, _ = roc_curve(y[idx_test], p_test)
        ax_roc.plot(fpr, tpr, label=f"{score_name} (AUC {auc:.2f})")
        prec, rec, _ = precision_recall_curve(y[idx_test], p_test)
        ax_pr.plot(rec, prec, label=f"{score_name} (AP {ap:.2f})")
        frac_pos, mean_pred = calibration_curve(y[idx_test], p_test, n_bins=10, strategy="uniform")
        ax_cal.plot(mean_pred, frac_pos, "o-", label=score_name)

        # 2) out-of-fold score for every player
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        scores[score_name] = cross_val_predict(make_model(features), X, y, cv=cv,
                                               method="predict_proba")[:, 1]

        # 3) what drives the score? (coefficients on standardised features)
        lr = model[-1]
        for f, c in zip(features, lr.coef_[0]):
            coefs.append({"model": score_name, "feature": f, "coefficient": round(c, 3),
                          "odds_multiplier_per_sd": round(float(np.exp(c)), 2)})

    ax_roc.plot([0, 1], [0, 1], "k--", lw=0.8, label="random guess")
    ax_roc.set(title="ROC curve (test set)", xlabel="False positive rate",
               ylabel="True positive rate")
    ax_pr.set(title="Precision-recall (test set)", xlabel="Recall (share of cases caught)",
              ylabel="Precision (share of alerts that are real)")
    ax_roc.legend(); ax_pr.legend()
    fig.tight_layout(); fig.savefig(FIG / "roc_pr.png", dpi=150)

    ax_cal.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfectly calibrated")
    ax_cal.set(title="Calibration (test set)", xlabel="Predicted probability",
               ylabel="Actual share that were cases")
    ax_cal.legend(); fig_cal.tight_layout(); fig_cal.savefig(FIG / "calibration.png", dpi=150)

    coef_df = pd.DataFrame(coefs).sort_values(["model", "coefficient"], ascending=[True, False])
    coef_df.to_csv("outputs/coefficients.csv", index=False)
    for name in TARGETS:
        top = coef_df[coef_df.model == name].head(5)
        print(f"\nTop drivers of {name}:")
        print(top[["feature", "odds_multiplier_per_sd"]].to_string(index=False))

    with sqlite3.connect(DB) as con:
        scores.to_sql("risk_scores", con, if_exists="replace", index=False)
    print("\nSaved risk_scores table, outputs/coefficients.csv and figures in outputs/figures/")


if __name__ == "__main__":
    main()
