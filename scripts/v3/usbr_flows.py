"""USBR monthly natural flows (spatial_data/usbr_nat_flows.csv) as a daily column, for the comparison
figures. Moved here from pipeline/naturalize.py on 2026-12-22; the timeseries no longer carry them."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

USBR_PATH = (Path(__file__).resolve().parents[2] / "shiny-app" / "ucol_natural" / "spatial_data"
             / "usbr_nat_flows.csv")


@lru_cache(maxsize=1)
def load_usbr():
    """Monthly mean cfs from acre-feet/month, one column per gage, 1980-2020."""
    br = pd.read_csv(USBR_PATH, encoding="utf-8-sig")
    br = br.rename(columns={c: c if c == "date" else str(c).strip().zfill(8) for c in br.columns})
    br["date"] = pd.to_datetime(br["date"], format="%m/%y")
    br = br.drop_duplicates(subset="date", keep="last").set_index("date")
    br = br[(br.index.year > 1979) & (br.index.year < 2021)]
    return br.mul(43560.0).div(br.index.days_in_month * 86400.0, axis=0)


def usbr_gages():
    return list(load_usbr().columns)


def add_usbr(df, gage):
    """df (daily DatetimeIndex) with Q_NATUSBR_cfs: each month's value on all its days, NaN without data."""
    br = load_usbr()
    df = df.copy()
    if gage not in br.columns:
        df["Q_NATUSBR_cfs"] = np.nan
        return df
    q = br[gage]
    last = q.last_valid_index() + pd.offsets.MonthEnd(1)
    df["Q_NATUSBR_cfs"] = q.reindex(df.index, method="ffill").where(df.index <= last)
    return df
