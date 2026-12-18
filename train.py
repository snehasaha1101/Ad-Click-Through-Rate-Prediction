"""
train.py
--------
Train and evaluate CTR models on the synthetic impression log.

Pipeline:
  1. Load data, split by TIME (not randomly) -> train on days 0-9, test on 10-13.
  2. Model A: Logistic Regression on one-hot features (interpretable baseline).
  3. Model B: LightGBM gradient-boosted trees (captures interactions).
  4. Evaluate with the metrics that actually matter for CTR:
        - ROC AUC          : ranking quality
        - Log loss         : probability quality (the training objective)
        - Normalized Entropy: the standard ad-tech metric (Facebook, 2014)
        - Calibration      : do predicted probabilities match reality?
  5. Save calibration + feature-importance plots.

Run:  python3 train.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # no display needed; save to file
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.calibration import calibration_curve
import lightgbm as lgb


CATEGORICAL = ["device_type", "os", "browser", "ad_format", "ad_position",
               "ad_size", "site_category", "user_segment", "publisher_id",
               "hour_of_day", "day_of_week"]
NUMERIC = ["bid_floor"]
TARGET = "click"


# ----------------------------------------------------------------------------
# Metric: Normalized Entropy (NE)
#   NE = log_loss(model) / log_loss(a model that always predicts the base CTR)
#   NE < 1  means the model beats the naive baseline. Lower is better.
#   This is THE headline metric in ad-tech CTR papers because it is
#   insensitive to the background click rate, so it is comparable across
#   traffic with different CTRs.
# ----------------------------------------------------------------------------
def normalized_entropy(y_true, y_prob):
    base = y_true.mean()
    eps = 1e-15
    y_prob = np.clip(y_prob, eps, 1 - eps)
    ll_model = -np.mean(y_true * np.log(y_prob) + (1 - y_true) * np.log(1 - y_prob))
    ll_base = -(base * np.log(base) + (1 - base) * np.log(1 - base))
    return ll_model / ll_base


def temporal_split(df, test_from_day=10):
    """Train on earlier days, test on later days.

    WHY not a random split? In production you train on the past and predict the
    future. A random split leaks future information and overstates performance.
    """
    train = df[df["day_index"] < test_from_day].copy()
    test = df[df["day_index"] >= test_from_day].copy()
    return train, test


def evaluate(name, y_true, y_prob):
    auc = roc_auc_score(y_true, y_prob)
    ll = log_loss(y_true, y_prob)
    ne = normalized_entropy(y_true.values, y_prob)
    pred_ctr = y_prob.mean()
    actual_ctr = y_true.mean()
    print(f"\n{name}")
    print(f"  ROC AUC            : {auc:.4f}")
    print(f"  Log loss           : {ll:.4f}")
    print(f"  Normalized Entropy : {ne:.4f}   (lower is better; <1 beats baseline)")
    print(f"  Predicted CTR      : {pred_ctr:.4%}  vs  actual {actual_ctr:.4%}  "
          f"(calibration gap {abs(pred_ctr - actual_ctr):.4%})")
    return {"name": name, "auc": auc, "log_loss": ll, "ne": ne,
            "pred_ctr": pred_ctr, "actual_ctr": actual_ctr}


def main():
    df = pd.read_csv("impressions.csv")
    train, test = temporal_split(df)
    print(f"Train: {len(train):,} rows (days 0-9)   "
          f"Test: {len(test):,} rows (days 10-13)")
    print(f"Train CTR: {train[TARGET].mean():.4%}   Test CTR: {test[TARGET].mean():.4%}")

    X_train, y_train = train[CATEGORICAL + NUMERIC], train[TARGET]
    X_test, y_test = test[CATEGORICAL + NUMERIC], test[TARGET]

    results = []

    # ------------------------------------------------------------------ #
    # Model A: Logistic Regression (one-hot) — interpretable baseline
    # ------------------------------------------------------------------ #
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", "passthrough", NUMERIC),
    ])
    # NOTE: we deliberately do NOT use class_weight="balanced".
    # Rebalancing a 96%/4% dataset inflates predicted probabilities and
    # destroys calibration -> useless for bidding, where we need the actual
    # P(click). The log-loss objective already handles imbalance correctly
    # on the natural distribution. (See README: "Why we don't rebalance".)
    lr = Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    lr.fit(X_train, y_train)
    p_lr = lr.predict_proba(X_test)[:, 1]
    results.append(evaluate("Logistic Regression (baseline)", y_test, pd.Series(p_lr)))

    # ------------------------------------------------------------------ #
    # Model B: LightGBM gradient-boosted trees
    #   Native categorical handling -> no one-hot explosion.
    #   Trees capture the interactions (video x above_fold, segment x site).
    # ------------------------------------------------------------------ #
    Xtr = X_train.copy()
    Xte = X_test.copy()
    for c in CATEGORICAL:
        Xtr[c] = Xtr[c].astype("category")
        Xte[c] = Xte[c].astype("category")

    gbm = lgb.LGBMClassifier(
        n_estimators=600,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=100,   # regularization: avoid tiny, noisy leaves
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    gbm.fit(Xtr, y_train, categorical_feature=CATEGORICAL)
    p_gbm = gbm.predict_proba(Xte)[:, 1]
    results.append(evaluate("LightGBM (gradient-boosted trees)", y_test, pd.Series(p_gbm)))

    # ------------------------------------------------------------------ #
    # Plot 1: calibration curves (predicted vs observed click rate)
    # ------------------------------------------------------------------ #
    plt.figure(figsize=(6, 6))
    for p, label in [(p_lr, "Logistic Regression"), (p_gbm, "LightGBM")]:
        frac_pos, mean_pred = calibration_curve(y_test, p, n_bins=10, strategy="quantile")
        plt.plot(mean_pred, frac_pos, marker="o", label=label)
    plt.plot([0, 0.2], [0, 0.2], "k--", alpha=0.5, label="perfectly calibrated")
    plt.xlabel("Predicted click probability")
    plt.ylabel("Observed click rate")
    plt.title("Calibration: predicted vs actual CTR")
    plt.legend()
    plt.tight_layout()
    plt.savefig("calibration.png", dpi=120)
    plt.close()

    # ------------------------------------------------------------------ #
    # Plot 2: LightGBM feature importance
    # ------------------------------------------------------------------ #
    imp = pd.Series(gbm.feature_importances_, index=CATEGORICAL + NUMERIC)
    imp = imp.sort_values()
    plt.figure(figsize=(7, 5))
    imp.plot(kind="barh")
    plt.xlabel("Importance (split gain count)")
    plt.title("LightGBM feature importance")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=120)
    plt.close()

    # ------------------------------------------------------------------ #
    # Summary table
    # ------------------------------------------------------------------ #
    summary = pd.DataFrame(results)[["name", "auc", "log_loss", "ne"]]
    summary.to_csv("results.csv", index=False)
    print("\n" + "=" * 60)
    print("Summary (saved to results.csv):")
    print(summary.to_string(index=False))
    print("\nPlots saved: calibration.png, feature_importance.png")


if __name__ == "__main__":
    main()
