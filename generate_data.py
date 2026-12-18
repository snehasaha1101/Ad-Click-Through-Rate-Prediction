"""
generate_data.py
----------------
Create a realistic synthetic ad-impression dataset for CTR prediction.

Why synthetic?
  We build the labels from a KNOWN latent click model. That means we can later
  check whether our trained model recovers the true signal, and there are no
  data-licensing issues. In an interview this is a strength: "I controlled the
  ground truth so I could validate my pipeline."

Each row = one ad impression. The target `click` is 1 if the user clicked.
Real-world CTR is low (~1-5%), so the dataset is intentionally imbalanced.
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)       # fixed seed -> reproducible
N_ROWS = 300_000                      # enough to be realistic, fast on a laptop


# ----------------------------------------------------------------------------
# 1. Categorical feature vocabularies (the kind of fields in a real ad log)
# ----------------------------------------------------------------------------
DEVICE_TYPES   = ["mobile", "desktop", "tablet", "ctv"]        # ctv = connected TV
OPERATING_SYS  = ["android", "ios", "windows", "macos", "other"]
BROWSERS       = ["chrome", "safari", "firefox", "edge", "inapp"]
AD_FORMATS     = ["display", "video", "native"]
AD_POSITIONS   = ["above_fold", "below_fold"]
AD_SIZES       = ["300x250", "728x90", "320x50", "160x600", "300x600"]
SITE_CATEGORIES = ["news", "sports", "entertainment", "shopping",
                   "finance", "gaming", "lifestyle"]
USER_SEGMENTS  = ["auto_intender", "sports_fan", "frequent_shopper",
                  "traveler", "gamer", "finance", "unknown"]
N_PUBLISHERS   = 50       # publisher ids 0..49


# ----------------------------------------------------------------------------
# 2. "True" effect of each category on click propensity (log-odds contribution)
#    These are the hidden coefficients the model should learn to approximate.
# ----------------------------------------------------------------------------
def _effects(categories, low=-0.6, high=0.6):
    """Assign each category a random log-odds effect."""
    vals = RNG.uniform(low, high, size=len(categories))
    return dict(zip(categories, vals))

EFF_DEVICE   = _effects(DEVICE_TYPES)
EFF_OS       = _effects(OPERATING_SYS)
EFF_BROWSER  = _effects(BROWSERS)
EFF_FORMAT   = {"display": -0.2, "video": 0.5, "native": 0.3}   # video clicks more
EFF_POSITION = {"above_fold": 0.4, "below_fold": -0.4}          # fold matters a lot
EFF_SIZE     = _effects(AD_SIZES)
EFF_SITECAT  = _effects(SITE_CATEGORIES)
EFF_SEGMENT  = _effects(USER_SEGMENTS, low=-0.8, high=0.8)
# Each publisher has its own quality effect
EFF_PUBLISHER = RNG.normal(0, 0.35, size=N_PUBLISHERS)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def generate(n_rows=N_ROWS):
    # --- sample raw categorical fields --------------------------------------
    device   = RNG.choice(DEVICE_TYPES, n_rows, p=[0.55, 0.30, 0.10, 0.05])
    os_      = RNG.choice(OPERATING_SYS, n_rows)
    browser  = RNG.choice(BROWSERS, n_rows)
    fmt      = RNG.choice(AD_FORMATS, n_rows, p=[0.6, 0.25, 0.15])
    position = RNG.choice(AD_POSITIONS, n_rows, p=[0.45, 0.55])
    size     = RNG.choice(AD_SIZES, n_rows)
    sitecat  = RNG.choice(SITE_CATEGORIES, n_rows)
    segment  = RNG.choice(USER_SEGMENTS, n_rows)
    pub_id   = RNG.integers(0, N_PUBLISHERS, n_rows)

    # time fields: spread impressions over 14 days
    ts_hours = RNG.integers(0, 14 * 24, n_rows)        # hours since start
    hour_of_day = ts_hours % 24
    day_index   = ts_hours // 24                        # 0..13, used for temporal split
    day_of_week = day_index % 7

    # bid floor (price the publisher sets), mildly correlated with position
    bid_floor = np.round(
        RNG.gamma(shape=2.0, scale=0.5, size=n_rows)
        + (position == "above_fold") * 0.4,
        3,
    )

    # --- build the latent log-odds (the "true" click model) -----------------
    logit = np.full(n_rows, -5.2)   # intercept -> realistic base CTR (~4-5%)

    logit += np.vectorize(EFF_DEVICE.get)(device)
    logit += np.vectorize(EFF_OS.get)(os_)
    logit += np.vectorize(EFF_BROWSER.get)(browser)
    logit += np.vectorize(EFF_FORMAT.get)(fmt)
    logit += np.vectorize(EFF_POSITION.get)(position)
    logit += np.vectorize(EFF_SIZE.get)(size)
    logit += np.vectorize(EFF_SITECAT.get)(sitecat)
    logit += np.vectorize(EFF_SEGMENT.get)(segment)
    logit += EFF_PUBLISHER[pub_id]

    # time-of-day effect: a smooth bump in the evening (users more active)
    logit += 0.35 * np.sin((hour_of_day - 6) / 24 * 2 * np.pi)

    # --- INTERACTIONS: these are the signal a linear (additive) model
    #     CANNOT represent but gradient-boosted trees CAN. This is what makes
    #     LightGBM genuinely win, not just a textbook claim. -------------------

    # (a) video ads above the fold do disproportionately well
    logit += ((fmt == "video") & (position == "above_fold")) * 1.3

    # (b) segment x site-category "match" bonus (right user on the right site)
    match = (
        ((segment == "sports_fan") & (sitecat == "sports"))
        | ((segment == "frequent_shopper") & (sitecat == "shopping"))
        | ((segment == "gamer") & (sitecat == "gaming"))
        | ((segment == "finance") & (sitecat == "finance"))
        | ((segment == "traveler") & (sitecat == "lifestyle"))
    )
    logit += match * 1.6

    # (c) device x format: video converts on CTV/mobile, not on desktop
    logit += ((fmt == "video") & np.isin(device, ["ctv", "mobile"])) * 0.9

    # (d) NON-MONOTONIC bid_floor effect: mid-priced inventory clicks best.
    #     A linear model can only fit a straight line through bid_floor;
    #     trees can carve out the "sweet spot" in the middle.
    logit += -0.8 * (bid_floor - 1.3) ** 2 + 0.5

    # irreducible noise -> no model can be perfect (realistic ceiling on AUC)
    logit += RNG.normal(0, 0.5, n_rows)

    # --- draw the click label from the true probability ---------------------
    p_true = sigmoid(logit)
    click = (RNG.uniform(size=n_rows) < p_true).astype(int)

    df = pd.DataFrame({
        "day_index": day_index,
        "hour_of_day": hour_of_day,
        "day_of_week": day_of_week,
        "device_type": device,
        "os": os_,
        "browser": browser,
        "ad_format": fmt,
        "ad_position": position,
        "ad_size": size,
        "site_category": sitecat,
        "user_segment": segment,
        "publisher_id": pub_id,
        "bid_floor": bid_floor,
        "click": click,
    })
    return df


if __name__ == "__main__":
    df = generate()
    df.to_csv("impressions.csv", index=False)
    ctr = df["click"].mean()
    print(f"Generated {len(df):,} impressions")
    print(f"Overall CTR: {ctr:.4%}  (clicks: {df['click'].sum():,})")
    print(f"Columns: {list(df.columns)}")
    print(df.head())
