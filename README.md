# FutureFocus 2026 — Optiver Prep Work

Code from Optiver FutureFocus 2026 (Mumbai) prep: Optibook trading bot, the
Volatility Lab prediction challenge, and the handoff (network feed) selection
analysis.

## Contents

```
optibook_v6_combined.py       Combined Optibook trading bot
vola_lab_model.py             Volatility Lab — RV prediction model
handoff_selection_analysis.py Handoff selection scoring + writeup
```

---

## `optibook_v6_combined.py` — Combined Trader

Single-process bot running three strategies against the Optibook exchange,
sharing one rate limiter so the combined message rate stays under the
exchange's cap.

- **Futures MM/arb** — fair value `F = X * exp(R*tau)` off a synthetic index
  `X = Σ(w_i * mid_i) / INDEX_DIV`. Takes when market crosses fair by more
  than `F_EDGE_TAKE`, otherwise pennies the book around fair ± half-spread.
- **Stock MM** (JPM, NVDA, XOM) — vol-aware half-spread (EWMA of recent
  returns), inventory-skewed fair value, penny-the-market quoting, size choked
  on the adding side near `MM_SOFT_LIMIT`.
- **Dual-listing arb** (NVDA/NVDA_DUAL, NVO/NVO_DUAL) — take-only, checked
  every `DUAL_EVERY` loops rather than every tick, since convergence plays out
  over seconds and resting quotes on both legs blew the message cap.
- **Single-point stock removal** — pulling a stock from `REMOVED` rescales
  `INDEX_DIV` by `remaining_weight / full_weight` so `X` stays continuous
  across a delisting event (AMZN was removed mid-session; divisor renormalized
  ~1000 → ~781.41). `_index()` also survivor-reweights at runtime so one
  missing book mid-loop doesn't stall the futures module.

Priority per loop: futures → stock MM → dual arb.

```python
bot = OB5XBot()
bot.run()
# or, in Jupyter/Colab, on a thread so you can reach `bot` from another cell:
# threading.Thread(target=bot.run, daemon=True).start()
```

---

## `vola_lab_model.py` — Volatility Lab

Predicts next-10-minute realized variance from the previous 10 minutes of
order-book data, scored by RMSE across `(stock_id, time_id)`.

**Model:** log-linear regression, shared slope, per-stock intercept:

```
log(next_variance) = intercept_stock + beta * log(realized_variance)
```

Held-out RMSE ≈ **2.985e-5**, beating gradient boosting, MLPs, ridge, and
cross-sectional features tried along the way.

Why this shape, from the data itself:
- Cross-stock RV correlation 0.69–0.88 → one common vol factor, so a stock's
  own RV is already close to a sufficient statistic.
- Per-stock slopes fit separately land in 0.79–0.94 → tight enough to justify
  a **shared** slope instead of 5 separate ones.
- Slope < 1 → mean reversion in vol; this is what the log-linear form
  corrects for relative to a naive "predict last RV" baseline.
- Per-stock intercepts range −0.86 to −2.35 → a real level difference across
  stocks that a single shared intercept would miss.

Validation is by `time_id` split (never by row) across 5 seeds — this
mattered: an in-sample score elsewhere in the cohort claimed 2.06e-5, which
turned out to not hold up out of sample.

```python
fitted = fit_log_linear(train_df)
preds = predict(fitted, test_df)
print(rmse(test_df["target"].values, preds))
```

---

## `handoff_selection_analysis.py` — Feed Handoff Selection

12 network handoffs (capture points) feeding the same market data; task was
to pick the best 2 to connect an autotrader to.

**Answer: `handoff_4` + `handoff_10`**, from a shortlist of `{handoff_1,
handoff_4, handoff_10}`, confirmed by both a weighted rank-average and a
min-max normalized composite score agreeing on the same top pair.

Four metrics, all decision-relevant (not near-saturated/duplicative ones):
mean effective (min) latency, p99 effective latency, both-drop rate, and
residual correlation (diversification).

Key structural finding: handoffs cluster by physical path —

```
C1 = {handoff_1, handoff_4, handoff_6}
C2 = {handoff_8, handoff_10, handoff_12}
C3 = {handoff_7, handoff_9, handoff_11}
C4 = {handoff_3, handoff_5}
H2 = {handoff_2}   (broken — see below)
```

Same-cluster pairs give ~zero tandem gain (they're the same path). Cross-
cluster pairs like handoff_4 (C1) + handoff_10 (C2) show genuine tandem
benefit and a balanced ~50/50 usage split.

**Notable finding:** `handoff_2` drops ~45% of packets while looking
perfectly normal on latency when it does arrive — invisible to a
latency-only ranking, so drop rate has to be checked separately.

**Sizing:** 2 handoffs is the core recommendation; a 3rd/4th (`handoff_12`,
then `handoff_1`) buys mostly redundancy against drops, with diminishing
returns after ~4.

```python
P = composite_scores(latmat)
top_pick(latmat)
```
