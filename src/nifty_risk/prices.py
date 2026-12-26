"""Load closing prices and repair splits, bonuses and rights issues.

When a share splits 10-for-1 its price drops 90%, but holders lose nothing:
they own ten times as many shares. Unadjusted data shows a fake crash.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "data" / "raw" / "nse_close_unadjusted.csv"

# (stock, first day at the new price, shares held after per share before)
SPLITS_AND_BONUSES = [
    ("HDFCBANK", "2011-07-14", 5),
    ("LT", "2013-07-11", 1.5),
    ("SUNPHARMA", "2013-07-29", 2),
    ("ASIANPAINT", "2013-07-30", 10),
    ("SBIN", "2014-11-20", 10),
    ("INFY", "2014-12-02", 2),
    ("ICICIBANK", "2014-12-04", 5),
    ("INFY", "2015-06-15", 2),
    ("ITC", "2016-07-01", 1.5),
    ("ICICIBANK", "2017-06-20", 1.1),
    ("LT", "2017-07-13", 1.5),
    ("RELIANCE", "2017-09-07", 2),
    ("TCS", "2018-05-31", 2),
    ("INFY", "2018-09-04", 2),
    ("NTPC", "2019-03-19", 1.2),
    ("HDFCBANK", "2019-09-19", 2),
]
# (stock, ex-date, new shares offered, per shares held, offer price)
RIGHTS_ISSUES = [
    ("TATASTEEL", "2018-01-31", 4, 25, 510),
    ("BHARTIARTL", "2019-04-23", 19, 67, 220),
]


def load_raw():
    return pd.read_csv(RAW_PATH, index_col="Date", parse_dates=["Date"])


def rights_factor(last_close, new, held, price):
    """Old price / theoretical price after cheaper new shares are added."""
    after = (held * last_close + new * price) / (held + new)
    return last_close / after


def adjust(raw):
    """Divide every price before an event by its factor."""
    prices = raw.astype(float).copy()
    for stock, day, factor in SPLITS_AND_BONUSES:
        prices.loc[prices.index < day, stock] /= factor
    for stock, day, new, held, price in RIGHTS_ISSUES:
        before = raw.index < day
        factor = rights_factor(raw.loc[before, stock].iloc[-1],
                               new, held, price)
        prices.loc[prices.index < day, stock] /= factor
    return prices


def load_returns():
    return adjust(load_raw()).pct_change().dropna()
