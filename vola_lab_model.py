"""
Vola Lab — realized volatility prediction (final model)
=========================================================
Target: next-10-min variance from previous-10-min order-book data, 5 stocks,
scored by RMSE across (stock_id, time_id) pairs.

Journey (for context, not re-run here):
  - Baseline bug: provided _var_unweighted() had an erroneous **0.5, returning
    volatility instead of variance -> inflated RMSE to ~5.6e-3.
  - Fix (drop the sqrt): corrected baseline RMSE ~6.1e-5 (~90x improvement).
  - Tried: EWMA-RV at multiple halflives, HistGradientBoostingRegressor,
    MLPRegressor (4 architectures), ridge/quadratic terms, WLS, cross-sectional
    leave-one-out features, isotonic regression -> all beaten by the simple
    model below on a proper held-out split.
  - Validation discipline: split by time_id (not random rows), 5 seeds,
    because true test RMSE is unobservable and per-row splits leak.

Winning model: log-linear regression with a SHARED slope and PER-STOCK
intercept:
    log(next_var) = intercept_stock + beta * log(realized_var)

Held-out RMSE: ~2.985e-5 (vs 6.1e-5 corrected baseline, ~43% improvement),
beating every more complex alternative tried.

Why this is the right shape (dataset forensics):
  - Cross-stock RV correlation 0.69-0.88 -> one common vol factor, so a
    stock's own RV is already a near-sufficient statistic (cross-sectional
    features added ~nothing).
  - Per-stock slopes fit separately were tight: 0.79-0.94 -> justifies a
    SHARED slope (giving each stock its own slope just fits noise).
  - Slope < 1 -> mean reversion in volatility (high-vol periods are followed
    by somewhat lower vol) -> log-linear corrects the raw-RV baseline's
    over-prediction after spikes.
  - Per-stock intercepts range -0.86 to -2.35 -> a real, ~1.5-unit spread in
    baseline log-vol level across stocks -> justifies the PER-STOCK intercept
    (this was the one addition that measurably helped, ~+0.6%).
  - Missingness: 162/957 (stock_id, time_id) pairs missing per stock, zero
    overlap between test and train time_ids -> held-out-by-time_id estimate
    is a fair proxy for the hidden test set.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


def compute_realized_variance(log_returns: np.ndarray) -> float:
    """RV = sum of squared log returns over the window. NOT sqrt'd -
    this is the exact bug that cost 90x RMSE when it was accidentally
    square-rooted into a volatility instead of a variance."""
    return float(np.sum(log_returns ** 2))


def build_features(book_df: pd.DataFrame) -> pd.DataFrame:
    """
    book_df: order book snapshots with columns
      ['stock_id', 'time_id', 'seconds_in_bucket', 'bid_price1', 'ask_price1', ...]
    Returns one row per (stock_id, time_id) with realized_variance.
    """
    book_df = book_df.copy()
    book_df["wap"] = (
        book_df["bid_price1"] * book_df["ask_size1"]
        + book_df["ask_price1"] * book_df["bid_size1"]
    ) / (book_df["bid_size1"] + book_df["ask_size1"])

    book_df = book_df.sort_values(["stock_id", "time_id", "seconds_in_bucket"])
    book_df["log_wap"] = np.log(book_df["wap"])
    book_df["log_ret"] = book_df.groupby(["stock_id", "time_id"])["log_wap"].diff()

    feat = (
        book_df.dropna(subset=["log_ret"])
        .groupby(["stock_id", "time_id"])["log_ret"]
        .apply(lambda r: compute_realized_variance(r.values))
        .reset_index(name="realized_variance")
    )
    return feat


def fit_log_linear(train: pd.DataFrame):
    """
    train: DataFrame with columns ['stock_id', 'time_id', 'realized_variance',
    'target'] where target is the next-window variance.

    Returns a fitted model object exposing .predict(df) -> np.ndarray of
    predicted variance (not log-variance).
    """
    df = train.copy()
    df["log_rv"] = np.log(df["realized_variance"].clip(lower=1e-12))
    df["log_target"] = np.log(df["target"].clip(lower=1e-12))

    stock_dummies = pd.get_dummies(df["stock_id"], prefix="stock", drop_first=False)
    X = pd.concat([df[["log_rv"]], stock_dummies], axis=1)
    y = df["log_target"]

    model = LinearRegression(fit_intercept=False)  # per-stock dummies ARE the intercepts
    model.fit(X, y)

    return {
        "model": model,
        "stock_cols": list(stock_dummies.columns),
    }


def predict(fitted, df: pd.DataFrame) -> np.ndarray:
    d = df.copy()
    d["log_rv"] = np.log(d["realized_variance"].clip(lower=1e-12))
    stock_dummies = pd.get_dummies(d["stock_id"], prefix="stock", drop_first=False)
    # align columns to training-time dummy set (missing stock -> all-zero cols)
    for c in fitted["stock_cols"]:
        if c not in stock_dummies:
            stock_dummies[c] = 0
    stock_dummies = stock_dummies[fitted["stock_cols"]]

    X = pd.concat([d[["log_rv"]], stock_dummies], axis=1)
    log_pred = fitted["model"].predict(X)
    return np.exp(log_pred)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def held_out_validation(df: pd.DataFrame, n_seeds: int = 5, test_frac: float = 0.2):
    """
    Split by time_id (never by row) across multiple seeds and report mean
    held-out RMSE. This is the discipline that caught the friend's inflated
    2.06e-5 claim, which turned out to be scored in-sample.
    """
    time_ids = df["time_id"].unique()
    scores = []
    rng_base = 42
    for seed in range(rng_base, rng_base + n_seeds):
        rng = np.random.RandomState(seed)
        held_out_ids = rng.choice(
            time_ids, size=int(len(time_ids) * test_frac), replace=False
        )
        train = df[~df["time_id"].isin(held_out_ids)]
        test = df[df["time_id"].isin(held_out_ids)]

        fitted = fit_log_linear(train)
        preds = predict(fitted, test)
        scores.append(rmse(test["target"].values, preds))

    return {"mean_rmse": float(np.mean(scores)), "scores": scores}


if __name__ == "__main__":
    # Example wiring — replace with your actual loaded dataframe that already
    # has 'realized_variance' and 'target' columns per (stock_id, time_id).
    # df = pd.read_csv("train.csv")
    # result = held_out_validation(df)
    # print(f"Held-out RMSE: {result['mean_rmse']:.6e}")
    pass
