from pathlib import Path

import numpy as np
import pandas as pd


def load_trm_log_returns(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Loads the raw TRM series and returns (dates, daily log returns).

    dates[i] is the date on which log_returns[i] was observed (the return from the
    previous available quote to this one, not necessarily the previous calendar day --
    the TRM does not update on weekends/holidays).
    """
    df = pd.read_csv(csv_path)
    df["vigenciadesde"] = pd.to_datetime(df["vigenciadesde"])
    df = df.sort_values("vigenciadesde").reset_index(drop=True)

    if df["vigenciadesde"].duplicated().any():
        raise ValueError("TRM dataset contains duplicate dates.")
    if df["valor"].isna().any() or (df["valor"] <= 0).any():
        raise ValueError("TRM dataset contains missing or non-positive exchange rate values.")

    prices = df["valor"].to_numpy()
    log_returns = np.diff(np.log(prices))
    dates = df["vigenciadesde"].to_numpy()[1:]
    return dates, log_returns
