# Ad Click-Through Rate (CTR) Prediction

Predict the probability that a user clicks an ad impression, using the kind of
log data a programmatic advertising / ad-exchange platform works with.

CTR prediction is the core ML problem behind digital-ad monetization: the
predicted click probability feeds directly into **bidding** and **ad ranking**.
A platform that estimates `P(click)` more accurately earns more revenue per
impression, which is why ad-tech teams invest heavily here.

---

## The problem in one line

> Given the context of an ad impression (device, publisher, ad format, user
> segment, time, price), estimate `P(click)` — a calibrated probability, not
> just a yes/no.

A **calibrated** probability matters because the number is used in a formula
(e.g. expected value = `P(click) × bid`). If the model says 5% it must click
~5% of the time, or every downstream bid is wrong.

---

## Data

The dataset is **synthetic** (`generate_data.py`), built from a *known* latent
click model. Each row is one impression with these fields:

| Field            | Meaning                                              |
|------------------|------------------------------------------------------|
| `hour_of_day`, `day_of_week`, `day_index` | when the impression happened |
| `device_type`    | mobile / desktop / tablet / ctv                      |
| `os`, `browser`  | client environment                                   |
| `ad_format`      | display / video / native                             |
| `ad_position`    | above_fold / below_fold                              |
| `ad_size`        | creative dimensions (e.g. 300x250)                   |
| `site_category`  | content category of the page                         |
| `user_segment`   | interest cohort of the user                          |
| `publisher_id`   | which publisher served the impression               |
| `bid_floor`      | minimum price the publisher set                      |
| `click`          | **target** — 1 if clicked, else 0                    |

- 300,000 impressions over 14 days
- Overall CTR ≈ **5%** (realistic; real CTR is ~1–5%)
- The target is drawn from a hidden log-odds model that includes
  **interactions** (e.g. video × above-the-fold, user-segment × site-match) and
  a **non-monotonic** bid-floor effect (mid-priced inventory clicks best).

**Why synthetic?** Because the ground-truth model is known, we can confirm the
pipeline recovers the real signal, and there is no data-licensing issue. The
interactions are the reason gradient-boosted trees genuinely beat a linear
model here — not just because "trees are fancier".

---

## Approach

Two models, from simple to strong:

1. **Logistic Regression** (one-hot encoded) — an interpretable, calibrated
   baseline. It assumes the log-odds are an *additive* function of the features.
2. **LightGBM** (gradient-boosted decision trees) — handles categoricals
   natively and captures feature *interactions* and non-linear effects that
   logistic regression cannot.

### Key design choices (and why)

- **Temporal split, not random.** Train on days 0–9, test on days 10–13. In
  production you always train on the past and predict the future; a random
  split leaks future information and inflates the score.
- **We do NOT rebalance the classes.** The data is ~95% non-clicks. Oversampling
  or `class_weight="balanced"` would improve "recall" but **destroy
  calibration** — the model would massively over-predict CTR. Since we need the
  true `P(click)` for bidding, we train on the natural distribution; log loss
  already handles imbalance correctly.
- **Metrics that fit the problem** (accuracy is useless here — predicting "no
  click" every time scores 95%):
  - **ROC AUC** — ranking quality (can the model order impressions by click
    likelihood?)
  - **Log loss** — probability quality; this is the training objective.
  - **Normalized Entropy (NE)** — the standard ad-tech metric (from Facebook's
    2014 CTR paper). `NE = log_loss(model) / log_loss(base-rate model)`.
    Below 1 means you beat the naive baseline; lower is better. NE is used
    because it's comparable across traffic with different background CTRs.
  - **Calibration** — do predicted probabilities match observed click rates?

---

## Results (test set, days 10–13)

| Model                | ROC AUC | Log loss | Normalized Entropy |
|----------------------|:-------:|:--------:|:------------------:|
| Logistic Regression  |  0.844  |  0.155   |       0.767        |
| **LightGBM**         |**0.857**|**0.150** |     **0.743**      |

- LightGBM wins on every metric — because the data has real interactions and a
  non-monotonic effect that a linear model cannot represent.
- Both models are **well calibrated** (predicted CTR within ~0.3% of actual) —
  see `calibration.png`.
- Top features (`feature_importance.png`): `bid_floor`, `publisher_id`,
  `hour_of_day`.

*(Exact numbers are reproducible with seed 42; they may shift by ±0.005.)*

---

## How to run

```bash
pip install scikit-learn pandas numpy matplotlib lightgbm
python3 generate_data.py     # creates impressions.csv
python3 train.py             # trains, evaluates, saves plots + results.csv
```

Outputs: `impressions.csv`, `results.csv`, `calibration.png`,
`feature_importance.png`.

---

## Scaling to production (system design)

This trains offline on 300K rows. A real exchange handles **hundreds of
billions of impressions per day**. The shape of a production system:

- **Feature pipeline.** Impression/click logs land in a data lake (Parquet on
  object storage). Spark jobs aggregate historical features (e.g. publisher
  CTR over the last 7 days) into a **feature store** with an offline copy (for
  training) and an online copy (low-latency key-value store, e.g. Redis) kept
  consistent.
- **Training.** Retrain daily/hourly on a rolling window. Distributed GBDT or a
  deep model for very high-cardinality features. Track experiments and model
  versions.
- **Serving.** The model is loaded behind a low-latency service. Each bid
  request must return in **single-digit milliseconds**, so the model is small /
  quantized and feature lookups are cached.
- **Online evaluation.** Offline AUC/NE gate a release; the real test is an
  **A/B test** measuring revenue and realized CTR. Monitor **calibration drift**
  — click behavior shifts, so a model calibrated last week can drift.
- **Feedback delay.** A click may arrive seconds to minutes after the
  impression, so label joining needs an attribution window.

---

## Files

| File                     | What it is                                    |
|--------------------------|-----------------------------------------------|
| `generate_data.py`       | builds the synthetic impression log           |
| `train.py`               | training + evaluation pipeline                |
| `impressions.csv`        | generated dataset                             |
| `results.csv`            | metric summary                                |
| `calibration.png`        | predicted vs actual CTR                       |
| `feature_importance.png` | LightGBM feature importance                   |
| `CTR_Project_Documentation_and_QnA.pdf` | writeup + interview Q&A        |
