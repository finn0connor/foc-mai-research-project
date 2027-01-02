"""Price spike labels, from notebooks/2_spikes/01_auction_spikes.ipynb.

A period is a spike when its price is beyond a rolling percentile of that same price
over the previous 30 days: above the 95th (up) or below the 5th (down). The outright
price is used, so gas stays in it as a possible driver.

    prices = auction_prices(master)                  # one column per auction
    thr = rolling_thresholds(prices["da"])
    labels = label_spikes(prices["da"], thr)         # columns: up, down

These labels describe what happened. A forecast made before the auction cannot use
them as inputs, or the thresholds behind them: the threshold moves through trading
day D using prices from that same auction. known_thresholds() gives the version
that is known when the forecast is made.
"""

import pandas as pd

from config.decision_points import DECISION_POINTS

WINDOW = "30D"
QUANTILES = {"p05": 0.05, "p95": 0.95}


def auction_prices(master):
    """Price of each auction (da, ida1, ida2, ida3), indexed by time_utc."""
    df = master.set_index("time_utc") if "time_utc" in master.columns else master
    return pd.DataFrame({name: df[dp["price"]] for name, dp in DECISION_POINTS.items()})


def rolling_thresholds(s, window=WINDOW, min_days=20):
    """Trailing percentiles over `window`, using only periods before t."""
    # IDA2 and IDA3 cover part of the day, so the minimum is in days of the price's own periods
    per_day = s.notna().sum() / (len(s) / 48)
    r = s.rolling(window, min_periods=int(min_days * per_day))
    thr = pd.DataFrame({k: r.quantile(q) for k, q in QUANTILES.items()}).shift(1)
    return thr.ffill().where(s.notna())


def known_thresholds(thr, trading_day):
    """Thresholds held at their value for the first period of each trading day, so they
    use prices up to the end of the day before and nothing from the auction itself."""
    day = pd.Series(pd.to_datetime(trading_day).to_numpy(), index=thr.index)
    return thr.groupby(day).transform("first").where(thr.notna())


def label_spikes(s, thr):
    """Boolean up / down flags; missing where the price or its threshold is missing."""
    out = pd.DataFrame({"up": s > thr["p95"], "down": s < thr["p05"]}).astype("boolean")
    out[~(s.notna() & thr["p95"].notna())] = pd.NA
    return out


def labels_by_slot(master, auction="da"):
    """Spike flags laid out like the forecasts: {"up", "down"} -> trading days x 48."""
    from src.data import to_slots

    s = auction_prices(master)[auction]
    labels = label_spikes(s, rolling_thresholds(s)).fillna(False).astype(float)
    frame = master[["trading_day", "time_ist"]].assign(
        up=labels["up"].to_numpy(), down=labels["down"].to_numpy())
    return {flag: to_slots(frame, flag) >= 0.5 for flag in ("up", "down")}
