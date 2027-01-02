# Sensitivity Analysis of Rare Events in Engineering Systems

**An application to forecasting day-ahead and intraday price spikes in the I-SEM**

My master's thesis (MAI, Trinity College Dublin), supervised by Asst. Prof. Rui Teixeira. It applies sensitivity analysis methods developed for rare events in engineering systems to price spikes in the Irish electricity market.

## Research question

**Are the inputs that explain typical prices the same ones that explain extreme prices?**

It is easy to assume an answer: gas sets the usual price, and low wind with little import capacity causes the spikes. This thesis measures whether that is true, and whether it changes across the four auctions for the same half-hour of electricity: day-ahead (DA), then intraday (IDA1, IDA2 and IDA3) as delivery gets closer.

## Approach

1. **Full model.** For each auction, forecast the price from every input available before it closes.
2. **Sensitivity analysis.** Compare how much each input contributes across all prices with how much it contributes at the extremes, including interactions between inputs.
3. **Surrogate.** Rebuild the model with only the inputs that matter, and measure how much accuracy is lost, overall and on spikes.

If time allows, the same approach will be tried on another European market.

## Status

| Stage | State |
|---|---|
| 1. Data | Master dataset built, February 2022 to September 2026 |
| 2. Spikes | Defined for DA and IDA1-3 |
| 3. Full models | DA models compared over one test year; IDA1-3 to do |
| 4. Sensitivity analysis | Next |
| 5. Surrogate | To do |

The thesis first targeted the imbalance price. That work is in [isem-imbalance-analysis](https://github.com/finn0connor/isem-imbalance-analysis), which also explains the change.

## The problem

For auction $a$, trading day $d$ and half-hour $s$, a model $f_a$ forecasts the price from the inputs known at the decision point:

```math
\hat{y}_{a,d,s} = f_a(\mathbf{x}_{a,d})_s
```

The contribution $\phi_i$ of input $i$ to each forecast (for example, its Shapley value) is then averaged in two ways, over all periods and over spikes only:

```math
I_i = \mathbb{E}\left[|\phi_i|\right] \qquad\qquad I_i^{\text{spike}} = \mathbb{E}\left[|\phi_i| \mid y \text{ is a spike}\right]
```

The research question is whether these two rankings differ, and how they change from one auction to the next.

- **Output:** the price for each half-hour of trading day D (23:00 D-1 to 23:00 D).
- **Decision points:** each forecast is made 45 minutes before the auction closes, using only what is known by then (`config/decision_points.py`).
- **Test period:** 1 October 2025 to 30 September 2026, the first year of the 30-minute DA. Models are retrained on a rolling basis, using only trading days before the one being forecast.
- **Spike:** a price above the 95th or below the 5th percentile of the same auction's prices over the previous 30 days.

| Auction | Decision point | Gate closure | Periods covered |
|---|---|---|---|
| DA | 10:15 D-1 | 11:00 D-1 | Whole trading day |
| IDA1 | 16:45 D-1 | 17:30 D-1 | Whole trading day |
| IDA2 | 07:15 D | 08:00 D | 11:00 to 23:00 |
| IDA3 | 13:15 D | 14:00 D | 17:00 to 23:00 |

### Inputs to the DA models

There are 39 inputs: 13 with a separate value for each of the 48 half-hours of the day, and 26 with one value per day. Models that forecast the whole day at once (LEAR, DNN) see every half-hour as its own input, so $13 \times 48 + 26 = 650$. LightGBM forecasts one half-hour at a time and sees 40: the 39 inputs for that half-hour, plus its position in the day.

Many of these inputs are strongly related, such as neighbouring half-hours or wind and residual load. The sensitivity analysis will therefore group related inputs rather than rank all 650 separately.

| Group | Inputs | Known at 10:15 D-1 because |
|---|---|---|
| Lagged prices | I-SEM DA for D-1, D-2, D-7; GB DA for D-1 | Those auctions cleared on D-2 or earlier |
| Forecasts for D | Wind (p10/p50/p90 and TSO), demand, interconnector availability, capacity by fuel | The latest forecast issued before 10:15 D-1 is used |
| Derived | Residual load, wind spread, daily summaries | Built from the above |
| Daily | Gas day-ahead and week-ahead, GBP/EUR | Value at 10:00 on D-2 (safe until publication times are checked) |
| Calendar | Day of week, holidays, season | |

## Results so far

Mean absolute error (EUR/MWh) of the DA forecasts over the 365-day test year:

| Model | All periods | Relative to naive | Highest 5% of prices | Lowest 5% of prices |
|---|---|---|---|---|
| LightGBM | 18.0 | 0.46 | 50.6 | 42.6 |
| Transformer | 21.9 | 0.56 | 68.0 | 40.6 |
| DNN | 22.2 | 0.57 | 72.4 | 40.5 |
| LEAR (3-year window) | 26.2 | 0.67 | 96.5 | 54.3 |
| NBEATSx | 26.5 | 0.68 | 68.3 | 36.9 |
| Naive (earlier days' prices) | 39.1 | 1.00 | 75.0 | 74.5 |

Every model beats the naive forecast on average, but the gain is much smaller for the highest prices, and LEAR does worse than naive there. Good average accuracy does not carry over to spikes, which is why the two are studied separately.

These results are provisional: they cover one year, and model settings have not yet been tuned on a separate validation year.

## Layout

    config/
      paths.py             where the data is on each machine
      datasets.py          cleaning rules for each raw file
      decision_points.py   the four auctions: decision time, periods, target price
      market.py            DA model settings: test period and inputs
    src/
      data_prep.py         raw CSVs -> master.parquet
      data.py              master.parquet -> model inputs, trading days x 48 slots
      spikes.py            spike thresholds and labels
      scaling.py           asinh price transform
      evaluation.py        rolling backtest, error metrics, Diebold-Mariano test
      plots.py
      models/              naive, lear, lgbm, dnn, transformer, nf_models
    notebooks/
      1_data/              what the models see, and leakage checks
      2_spikes/            spike definition for each auction
      3_forecasting/       one notebook per model, then the comparison
    results/               saved test-year forecasts

The code flows one way: raw CSVs, master dataset, model inputs, saved forecasts, comparison. Notebooks hold the reasoning and results; anything used twice lives in `src/`.

## Data

The data is not included. `python -m src.data_prep` reads the raw CSVs and writes the master dataset:

    thesis-data/
      individual_csvs/30_min/<category>/<dataset>.csv    raw, never edited
      processed/master.parquet                           built by src/data_prep.py

The folder's location is set in `config/paths.py` or through the `THESIS_DATA` environment variable.

## Setup (Windows)

    setup.bat
    .venv\Scripts\activate
    python -m src.data_prep
    jupyter lab

For a GPU, install the CUDA build of PyTorch afterwards (see pytorch.org). `neuralforecast` (NBEATSx and TFT only) pulls in a lot. If it fails to install, remove it from `requirements.txt`; everything else works without it.

## Reference

Lago, J., Marcjasz, G., De Schutter, B. and Weron, R. (2021). [Forecasting day-ahead electricity prices: A review of state-of-the-art algorithms, best practices and an open-access benchmark](https://doi.org/10.1016/j.apenergy.2021.116983). *Applied Energy*.
