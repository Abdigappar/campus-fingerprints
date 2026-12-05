"""Turn raw API input (clicks, days, shares...) into model features.

Kept separate and light (numpy + pandas only) so the API and tests can use
it without torch or matplotlib.
"""
import numpy as np
import pandas as pd


def to_model_frame(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    df["log_clicks"] = np.log1p(df["clicks"])
    per_day = df["clicks"] / df["active_days"].replace(0, np.nan)
    df["log_clicks_per_day"] = np.log1p(per_day.fillna(0))
    return df
