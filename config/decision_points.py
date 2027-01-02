"""The four auctions: when each forecast is made and which prices it targets.

Trading day D runs 23:00 D-1 to 23:00 D, Irish local time. Each decision point is
45 minutes before the auction's gate closure, to allow time to act on the forecast.
An input may be used only if it arrived strictly before the decision point.

| Auction | Gate closure | Decision point | Periods covered |
|---------|--------------|----------------|-----------------|
| DA      | 11:00 D-1    | 10:15 D-1      | 23:00 to 23:00  |
| IDA1    | 17:30 D-1    | 16:45 D-1      | 23:00 to 23:00  |
| IDA2    | 08:00 D      | 07:15 D        | 11:00 to 23:00  |
| IDA3    | 14:00 D      | 13:15 D        | 17:00 to 23:00  |

IDA3 gate closure is still to be confirmed against the SEMOpx timetable.
"""

import pandas as pd

LOCAL_TZ = "Europe/Dublin"

# cutoff: decision point as (day offset from D, Irish local time)
# window: delivery periods the auction covers on day D (None = whole trading day)
# price:  target column in master.parquet
DECISION_POINTS = {
    "da":   {"cutoff": (-1, "10:15"), "window": None,
             "price": "isem_price_da_act_eur_mwh"},
    "ida1": {"cutoff": (-1, "16:45"), "window": None,
             "price": "isem_price_ida1_act_eur_mwh"},
    "ida2": {"cutoff": (0, "07:15"), "window": ("11:00", "23:00"),
             "price": "isem_price_ida2_act_eur_mwh"},
    "ida3": {"cutoff": (0, "13:15"), "window": ("17:00", "23:00"),
             "price": "isem_price_ida3_act_eur_mwh"},
}

# Forecast arrival times are stored in UTC
TICK_TZ = "UTC"

# A forecast version older than this at the decision point is treated as missing
LOOKBACK = pd.Timedelta(days=3)
