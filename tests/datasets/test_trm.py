import numpy as np
import pandas as pd
import pytest

from bayesian_regime_detector.datasets.trm import load_trm_log_returns


def _write_csv(tmp_path, rows):
    df = pd.DataFrame(rows, columns=["valor", "unidad", "vigenciadesde", "vigenciahasta"])
    path = tmp_path / "trm.csv"
    df.to_csv(path, index=False)
    return path


def test_returns_one_fewer_value_than_prices(tmp_path):
    rows = [
        [1000.0, "COP", "2020-01-01", "2020-01-01"],
        [1010.0, "COP", "2020-01-02", "2020-01-02"],
        [1005.0, "COP", "2020-01-03", "2020-01-03"],
    ]
    path = _write_csv(tmp_path, rows)
    dates, log_returns = load_trm_log_returns(path)
    assert len(log_returns) == 2
    assert len(dates) == 2


def test_log_return_values_are_correct(tmp_path):
    rows = [
        [1000.0, "COP", "2020-01-01", "2020-01-01"],
        [1010.0, "COP", "2020-01-02", "2020-01-02"],
    ]
    path = _write_csv(tmp_path, rows)
    _, log_returns = load_trm_log_returns(path)
    assert log_returns[0] == pytest.approx(np.log(1010.0 / 1000.0))


def test_dates_are_sorted_ascending_even_if_input_is_not(tmp_path):
    rows = [
        [1005.0, "COP", "2020-01-03", "2020-01-03"],
        [1000.0, "COP", "2020-01-01", "2020-01-01"],
        [1010.0, "COP", "2020-01-02", "2020-01-02"],
    ]
    path = _write_csv(tmp_path, rows)
    dates, _ = load_trm_log_returns(path)
    assert np.all(dates[:-1] <= dates[1:])


def test_rejects_duplicate_dates(tmp_path):
    rows = [
        [1000.0, "COP", "2020-01-01", "2020-01-01"],
        [1010.0, "COP", "2020-01-01", "2020-01-01"],
    ]
    path = _write_csv(tmp_path, rows)
    with pytest.raises(ValueError):
        load_trm_log_returns(path)


def test_rejects_non_positive_values(tmp_path):
    rows = [
        [1000.0, "COP", "2020-01-01", "2020-01-01"],
        [0.0, "COP", "2020-01-02", "2020-01-02"],
    ]
    path = _write_csv(tmp_path, rows)
    with pytest.raises(ValueError):
        load_trm_log_returns(path)


def test_loads_the_real_downloaded_trm_dataset():
    real_path = "data/raw/trm.csv"
    dates, log_returns = load_trm_log_returns(real_path)
    assert len(dates) == len(log_returns) > 8000
    assert np.all(np.isfinite(log_returns))
