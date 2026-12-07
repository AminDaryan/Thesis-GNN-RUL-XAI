"""The answer key on N-CMAPSS: DS01 wears one module, and the sensors behind it come out on top."""

from pathlib import Path

import pandas as pd
import pytest

from thesis_gnn_rul_xai.explain.ground_truth import (
    moving_parameters,
    sensor_response,
    set_against_truth,
)

CACHE = Path(__file__).resolve().parents[1] / "data" / "processed" / "ncmapss"


def _ds01() -> tuple[pd.DataFrame, pd.DataFrame]:
    flights, health = CACHE / "N-CMAPSS_DS01-005_flights.csv", CACHE / "N-CMAPSS_DS01-005_health.csv"
    if not (flights.exists() and health.exists()):
        pytest.skip("DS01 has not been read yet: put its .h5 file under data/raw/ and run "
                    "python scripts/prepare_data.py --check --subset DS01.")
    return pd.read_csv(flights), pd.read_csv(health)


def test_ds01_wears_the_hpt_efficiency_and_nothing_else():
    """Of the ten health parameters, only the HPT's efficiency changes in DS01 (Arias Chao et al., 2021, Table 2)."""
    _, health = _ds01()
    assert moving_parameters(health) == ["HPT_eff_mod"]


def test_ds01_answer_key_puts_the_turbine_temperatures_and_core_speed_first():
    """T48 and T50 move most with the wear, then Nc; the inlet and bypass pressures do not move at all."""
    flights, health = _ds01()
    truth = sensor_response(flights, health)
    assert list(truth.sensor[:3]) == ["T48", "T50", "Nc"]
    by = truth.set_index("sensor")
    assert by.loc["T50", "wear_partial_r2"] > 0.99 and by.loc["T48", "wear_partial_r2"] > 0.95
    assert max(by.loc[s, "wear_partial_r2"] for s in ("P2", "P15", "P21", "P50")) < 0.01
    # Less HPT efficiency heats the turbine exit and slows the core.
    assert by.loc["T48", "per_0.01_HPT_eff_mod"] < 0 < by.loc["Nc", "per_0.01_HPT_eff_mod"]


def test_an_explanation_that_follows_the_wear_agrees_with_it():
    """An explanation ranking the sensors exactly as the answer key does has a rank correlation of 1."""
    flights, health = _ds01()
    truth = sensor_response(flights, health)
    same = dict(zip(truth.sensor, truth.wear_shift_sd, strict=True))
    reversed_ = dict(zip(truth.sensor, truth.wear_shift_sd[::-1], strict=True))
    table = set_against_truth(truth, {"same": same, "reversed": reversed_})
    assert table.attrs["spearman_with_wear_shift"]["same"] == pytest.approx(1.0)
    assert table.attrs["spearman_with_wear_shift"]["reversed"] == pytest.approx(-1.0)
