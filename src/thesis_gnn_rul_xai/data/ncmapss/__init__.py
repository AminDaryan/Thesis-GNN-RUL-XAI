"""Reads one N-CMAPSS file and turns it into one row per flight, with the answer key kept apart.

Read README.md in this folder. It explains the file layout, why each flight is
reduced to one row, and why the health parameters never reach the network.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ...utils.logging_setup import get_logger
from ..datasets import NCMAPSS
from ..loading import CMAPSSData
from ..sensors import (
    CYCLE_COL,
    NCMAPSS_FLIGHT_CONDITIONS,
    NCMAPSS_MEASUREMENTS,
    UNIT_COL,
)

__all__ = [
    "DOWNLOAD_URL",
    "EXPECTED_UNITS",
    "HEALTH_PARAMETERS",
    "SUBSET_DESCRIPTION",
    "NCMAPSSData",
    "find_subset_file",
    "load_ncmapss_subset",
    "missing_h5py_message",
    "read_flights",
]

logger = get_logger(__name__)

# Where the official files come from: entry 17, "Turbofan Engine Degradation
# Simulation-2", of NASA's Prognostics Center of Excellence data set
# repository (page read 2026-12-05). Quoted in the error a first-time user is
# most likely to hit.
DOWNLOAD_URL = (
    "https://phm-datasets.s3.amazonaws.com/NASA/"
    "17.+Turbofan+Engine+Degradation+Simulation+Data+Set+2.zip"
)

# The ten health parameters theta, in the order of Table 7 of Arias Chao et al.
# (2021). The simulation imposed them; they are the answer key for the
# explanations and are never given to the network (ASSUMPTION A-47).
HEALTH_PARAMETERS: tuple[str, ...] = (
    "fan_eff_mod", "fan_flow_mod", "LPC_eff_mod", "LPC_flow_mod",
    "HPC_eff_mod", "HPC_flow_mod", "HPT_eff_mod", "HPT_flow_mod",
    "LPT_eff_mod", "LPT_flow_mod",
)

# The auxiliary columns of Table 8: engine, flight, flight class, health state.
AUXILIARY: tuple[str, ...] = ("unit", "cycle", "Fc", "hs")

# Table 2 of Arias Chao et al. (2021), "Overview of the datasets": engines,
# flight classes, failure modes, the modules whose efficiency (E) or flow (F)
# degrades, and the number of samples. The five DS08 files are one dataset in
# Table 2 (footnote 1), so its row is not split among them.
SUBSET_DESCRIPTION: dict[str, dict[str, object]] = {
    "DS01": {"units": 10, "flight_classes": "1, 2, 3", "failure_modes": 1,
             "degraded": "HPT E", "samples": "7.6 M"},
    "DS02": {"units": 9, "flight_classes": "1, 2, 3", "failure_modes": 2,
             "degraded": "HPT E; LPT E, F", "samples": "6.5 M"},
    "DS03": {"units": 15, "flight_classes": "1, 2, 3", "failure_modes": 1,
             "degraded": "HPT E; LPT E, F", "samples": "9.8 M"},
    "DS04": {"units": 10, "flight_classes": "2, 3", "failure_modes": 1,
             "degraded": "Fan E, F", "samples": "10.0 M"},
    "DS05": {"units": 10, "flight_classes": "1, 2, 3", "failure_modes": 1,
             "degraded": "HPC E, F", "samples": "6.9 M"},
    "DS06": {"units": 10, "flight_classes": "1, 2, 3", "failure_modes": 1,
             "degraded": "LPC E, F; HPC E, F", "samples": "6.8 M"},
    "DS07": {"units": 10, "flight_classes": "1, 2, 3", "failure_modes": 1,
             "degraded": "LPT E, F", "samples": "7.2 M"},
    **{f"DS08{part}": {"units": None, "flight_classes": "1, 2, 3", "failure_modes": 1,
                       "degraded": "All five, E and F", "samples": "Part of 35.6 M"}
       for part in "abcde"},
}

# How many engines (development and test together) each file should hold, from
# the "# Units" column of Table 2 of Arias Chao et al. (2021). DS08 is split
# into five files (footnote 1) whose engine counts the paper does not give.
EXPECTED_UNITS: dict[str, int] = {
    subset: int(facts["units"]) for subset, facts in SUBSET_DESCRIPTION.items()
    if facts["units"] is not None
}

# The columns of the table the network's stages read, in this order.
_INPUT_SYMBOLS: tuple[str, ...] = tuple(
    s.symbol for s in (*NCMAPSS_FLIGHT_CONDITIONS, *NCMAPSS_MEASUREMENTS)
)

# Rows read from the file at a time. A file holds millions of rows of 8-byte
# numbers; reading in blocks keeps memory to a few hundred megabytes.
_BLOCK_ROWS = 500_000

# Changes whenever the reduction to one row per flight changes, so that a
# cached table made by older code is never reused.
_REDUCTION_VERSION = 1


class NCMAPSSData(CMAPSSData):
    """One loaded N-CMAPSS sub-dataset: the per-flight tables the pipeline reads, and the answer key beside them.

    ``train`` and ``test`` hold engine, flight, the 4 flight conditions, the 14
    measured sensors and the label ``rul``; nothing else. ``health`` holds,
    for the same flights, the 10 health parameters, the health-state flag
    ``hs``, the flight class ``Fc`` and which split the engine belongs to.
    ``health`` is for checking explanations afterwards and must never be
    joined to what the network sees.
    """

    def __init__(
        self,
        subset: str,
        train: pd.DataFrame,
        test: pd.DataFrame,
        test_rul: pd.Series,
        health: pd.DataFrame,
        diagnostics: dict[str, object],
    ) -> None:
        super().__init__(subset=subset, train=train, test=test, test_rul=test_rul)
        self.health = health
        self.diagnostics = diagnostics


@dataclass(frozen=True)
class _FlightTables:
    """The two per-flight tables of one split of one file."""

    inputs: pd.DataFrame
    health: pd.DataFrame
    within_flight_rul_spread: int
    samples: int


def find_subset_file(subset: str, data_dir: str | Path) -> Path:
    """The .h5 file of one sub-dataset, such as data/raw/N-CMAPSS_DS02-006.h5.

    NASA's names carry a suffix (DS02-006), so the file is found by its prefix
    anywhere under ``data_dir``, which also covers the folder the zip unpacks to.
    """
    if subset not in NCMAPSS.subsets:
        raise ValueError(f"subset must be one of {list(NCMAPSS.subsets)}, got {subset!r}.")
    data_dir = Path(data_dir)
    # The sub-dataset's name must be followed by "-" or ".h5", so that "DS08"
    # cannot pick up "DS08a" and "DS01" cannot pick up a file named "DS010".
    found = sorted(
        path for pattern in (f"N-CMAPSS_{subset}-*.h5", f"N-CMAPSS_{subset}.h5")
        for path in data_dir.rglob(pattern)
    )
    if not found:
        raise FileNotFoundError(
            f"No N-CMAPSS file for {subset} under {data_dir}.\n\n"
            "The files are not included in this repository. Download the zip "
            "'Turbofan Engine Degradation Simulation Data Set 2' from NASA's "
            "Prognostics Center of Excellence repository:\n\n"
            f"    {DOWNLOAD_URL}\n\n"
            "unpack it, and put the file named N-CMAPSS_" + subset + "-<number>.h5 "
            "into data/raw/ncmapss/. See data/raw/README.md."
        )
    if len(found) > 1:
        raise FileNotFoundError(
            f"More than one N-CMAPSS file for {subset} under {data_dir}: "
            f"{[str(p) for p in found]}. Keep one, so it is clear which was used."
        )
    return found[0]


def _decode_names(raw: np.ndarray) -> list[str]:
    """The variable names stored in the file, as plain text."""
    names = []
    for value in np.asarray(raw).ravel():
        names.append(value.decode("utf-8") if isinstance(value, bytes) else str(value))
    return [name.strip() for name in names]


def _require_names(found: list[str], expected: tuple[str, ...], key: str, path: Path) -> list[int]:
    """Where each documented name sits among the file's columns; refuses a file that differs from the paper."""
    if sorted(found) != sorted(expected):
        raise ValueError(
            f"{path.name}: {key} holds {found}, but Arias Chao et al. (2021) "
            f"documents {list(expected)}. The file may not be an official "
            "N-CMAPSS file; it is not read, so no input is guessed."
        )
    return [found.index(name) for name in expected]


def _reduce_split(h5file: object, split: str, path: Path) -> _FlightTables:
    """Average each flight's samples into one row (ASSUMPTION A-48), block by block."""
    w_order = _require_names(
        _decode_names(h5file["W_var"][()]),
        tuple(s.symbol for s in NCMAPSS_FLIGHT_CONDITIONS), "W_var", path)
    xs_order = _require_names(
        _decode_names(h5file["X_s_var"][()]),
        tuple(s.symbol for s in NCMAPSS_MEASUREMENTS), "X_s_var", path)
    theta_order = _require_names(
        _decode_names(h5file["T_var"][()]), HEALTH_PARAMETERS, "T_var", path)
    aux_order = _require_names(
        _decode_names(h5file["A_var"][()]), AUXILIARY, "A_var", path)

    w_data, xs_data = h5file[f"W_{split}"], h5file[f"X_s_{split}"]
    theta_data, y_data, a_data = h5file[f"T_{split}"], h5file[f"Y_{split}"], h5file[f"A_{split}"]
    n_rows = int(a_data.shape[0])
    for dataset in (w_data, xs_data, theta_data, y_data):
        if int(dataset.shape[0]) != n_rows:
            raise ValueError(f"{path.name}: the {split} arrays do not have the same number of rows.")

    sums: list[pd.DataFrame] = []
    for start in range(0, n_rows, _BLOCK_ROWS):
        stop = min(start + _BLOCK_ROWS, n_rows)
        aux = np.asarray(a_data[start:stop], dtype=float)[:, aux_order]
        block = pd.DataFrame(
            np.column_stack([
                np.asarray(w_data[start:stop], dtype=float)[:, w_order],
                np.asarray(xs_data[start:stop], dtype=float)[:, xs_order],
                np.asarray(theta_data[start:stop], dtype=float)[:, theta_order],
            ]),
            columns=[*_INPUT_SYMBOLS, *HEALTH_PARAMETERS],
        )
        block[UNIT_COL] = aux[:, 0].astype(int)
        block[CYCLE_COL] = aux[:, 1].astype(int)
        block["Fc"] = aux[:, 2]
        block["hs"] = aux[:, 3]
        block["rul"] = np.asarray(y_data[start:stop], dtype=float).ravel()
        grouped = block.groupby([UNIT_COL, CYCLE_COL], sort=False)
        means = [*_INPUT_SYMBOLS, *HEALTH_PARAMETERS]
        part = grouped[means].sum()
        part["_samples"] = grouped.size()
        # Health state and label are not averaged: the first and last sample
        # of the flight are kept, and any difference inside a flight recorded.
        part["hs_first"] = grouped["hs"].first()
        part["hs_last"] = grouped["hs"].last()
        part["Fc"] = grouped["Fc"].first()
        part["rul_first"] = grouped["rul"].first()
        part["rul_min"] = grouped["rul"].min()
        part["rul_max"] = grouped["rul"].max()
        sums.append(part)

    # A flight can straddle two blocks: sums and counts are added, extremes
    # combined, and the first values taken from the earlier block.
    stacked = pd.concat(sums)
    keys = stacked.groupby(level=[0, 1], sort=False)
    means = [*_INPUT_SYMBOLS, *HEALTH_PARAMETERS]
    totals = keys[[*means, "_samples"]].sum()
    flights = totals[means].div(totals["_samples"], axis=0)
    flights["Fc"] = keys["Fc"].first()
    flights["hs"] = keys["hs_first"].first()
    flights["rul"] = keys["rul_first"].first()
    spread = int((keys["rul_max"].max() - keys["rul_min"].min()).max()) if len(stacked) else 0
    hs_changes = int((keys["hs_first"].first() != keys["hs_last"].last()).sum())
    if hs_changes:
        logger.info(
            "%s %s: the health-state flag changes inside %d flight(s); each "
            "flight keeps its first sample's flag.", path.name, split, hs_changes)
    flights = flights.reset_index().sort_values([UNIT_COL, CYCLE_COL]).reset_index(drop=True)
    flights["rul"] = flights["rul"].round().astype(int)

    inputs = flights[[UNIT_COL, CYCLE_COL, *_INPUT_SYMBOLS, "rul"]].copy()
    health = flights[[UNIT_COL, CYCLE_COL, *HEALTH_PARAMETERS, "hs", "Fc"]].copy()
    health["split"] = "train" if split == "dev" else "test"
    return _FlightTables(inputs, health, spread, n_rows)


def missing_h5py_message(path: str | Path) -> str:
    """What to run when h5py is missing: the exact command for the Python that is running now."""
    return (
        f"Reading {Path(path).name} needs the h5py package, which the Python running this "
        f"code does not have:\n    {sys.executable}\n"
        "Install it into that same Python, then start the job again:\n"
        f'    "{sys.executable}" -m pip install h5py\n'
        "A sub-dataset read once is kept as a table in data/processed/ncmapss/, and "
        "after that it loads without h5py."
    )


def read_flights(path: str | Path) -> tuple[_FlightTables, _FlightTables]:
    """Read one N-CMAPSS file and return its development and test splits as one row per flight."""
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(missing_h5py_message(path)) from exc
    path = Path(path)
    with h5py.File(path, "r") as h5file:
        return _reduce_split(h5file, "dev", path), _reduce_split(h5file, "test", path)


def _cache_paths(cache_dir: Path, source: Path) -> tuple[Path, Path, Path]:
    stem = source.stem
    return (cache_dir / f"{stem}_flights.csv", cache_dir / f"{stem}_health.csv",
            cache_dir / f"{stem}_source.json")


def _source_record(source: Path) -> dict[str, object]:
    stat = source.stat()
    return {"file": source.name, "bytes": stat.st_size, "modified_ns": stat.st_mtime_ns,
            "reduction_version": _REDUCTION_VERSION}


def _read_with_cache(source: Path, cache_dir: Path | None) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """The per-flight tables of one file, from the cache when it was made from this very file."""
    if cache_dir is not None:
        flights_csv, health_csv, record_json = _cache_paths(cache_dir, source)
        if record_json.is_file() and flights_csv.is_file() and health_csv.is_file():
            record = json.loads(record_json.read_text(encoding="utf-8"))
            if {k: record.get(k) for k in _source_record(source)} == _source_record(source):
                logger.info("Read %s's flights from the cache in %s.", source.name, cache_dir)
                return (pd.read_csv(flights_csv), pd.read_csv(health_csv),
                        record.get("diagnostics", {}))

    logger.info("Reducing %s to one row per flight; this reads the whole file once.", source.name)
    development, test = read_flights(source)
    flights = pd.concat([development.inputs.assign(split="train"),
                         test.inputs.assign(split="test")], ignore_index=True)
    health = pd.concat([development.health, test.health], ignore_index=True)
    diagnostics = {
        "samples": {"development": development.samples, "test": test.samples},
        "rul_spread_within_a_flight": max(development.within_flight_rul_spread,
                                          test.within_flight_rul_spread),
    }
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        flights.to_csv(flights_csv, index=False)
        health.to_csv(health_csv, index=False)
        record_json.write_text(json.dumps({**_source_record(source), "diagnostics": diagnostics},
                                          indent=2), encoding="utf-8")
    return flights, health, diagnostics


def load_ncmapss_subset(
    subset: str = "DS01",
    *,
    data_dir: str | Path,
    cache_dir: str | Path | None = None,
) -> NCMAPSSData:
    """Read one N-CMAPSS sub-dataset as one row per flight, development engines as ``train``."""
    source = find_subset_file(subset, data_dir)
    flights, health, diagnostics = _read_with_cache(
        source, Path(cache_dir) if cache_dir is not None else None)

    train = flights[flights["split"] == "train"].drop(columns="split").reset_index(drop=True)
    test = flights[flights["split"] == "test"].drop(columns="split").reset_index(drop=True)
    overlap = set(train[UNIT_COL]) & set(test[UNIT_COL])
    if overlap:
        raise ValueError(
            f"{source.name}: engine(s) {sorted(overlap)} appear in both the development "
            "and the test split; the file cannot be used without leaking test engines.")

    # Test engines are recorded until they fail, like the development ones,
    # so the label of every test row is in the file; this series is kept for
    # the parts of the code that ask for one label per test engine.
    test_rul = test.groupby(UNIT_COL)["rul"].last().astype(int)
    test_rul.name = "rul_at_last_cycle"

    units = int(train[UNIT_COL].nunique() + test[UNIT_COL].nunique())
    expected = EXPECTED_UNITS.get(subset)
    if expected is not None and units != expected:
        logger.warning(
            "%s holds %d engines; Table 2 of Arias Chao et al. (2021) lists %d for %s. "
            "Investigate this before reporting any result computed from it.",
            source.name, units, expected, subset)
    diagnostics = {**diagnostics, "file": source.name, "engines": units,
                   "development_engines": sorted(int(u) for u in train[UNIT_COL].unique()),
                   "test_engines": sorted(int(u) for u in test[UNIT_COL].unique())}
    logger.info(
        "Loaded %s: %d flights over %d development engines, %d flights over %d test engines.",
        source.name, len(train), train[UNIT_COL].nunique(), len(test), test[UNIT_COL].nunique())
    return NCMAPSSData(subset=subset, train=train, test=test, test_rul=test_rul,
                       health=health, diagnostics=diagnostics)
