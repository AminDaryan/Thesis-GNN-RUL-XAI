"""Reads the simulated NMC811 battery cells and turns every check-up into one row, with the answer key kept apart.

Read README.md in this folder. It explains the files, which cells are kept and
why, how the labels are worked out, and what the answer key holds.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from ...utils.logging_setup import get_logger
from ...utils.paths import processed_data_dir
from ..datasets import BATTERY
from ..loading import CMAPSSData
from ..sensors import (
    BATTERY_LOSS_SYMBOLS,
    BATTERY_SENSOR_SYMBOLS,
    BATTERY_WINDOW_EDGES,
    CYCLE_COL,
    UNIT_COL,
)

__all__ = [
    "CAUSES",
    "DOWNLOAD_URL",
    "LOSSES",
    "SUBSET_DESCRIPTION",
    "BatteryData",
    "SimulatedCurves",
    "battery_tables",
    "cause_fingerprints",
    "cell_losses",
    "equal_charge_edges",
    "find_battery_files",
    "load_battery_subset",
    "load_curves",
    "losses_over_time",
    "window_charges",
]

logger = get_logger(__name__)

# The record the files come from: Dubarry & Beck (2021), CC BY 4.0.
DOWNLOAD_URL = "https://data.mendeley.com/datasets/pb5xpv8z5r/1"

# The four data files with the SHA-256 the record publishes for each.
DUTY_FILE = "Gr-NMC811_Co25_cha_142216duty.mat"
FILES: dict[str, str] = {
    DUTY_FILE: "10f93f87afbfbea69bba3ba964fcb844c25da8f940dcc322d2d3fd6f02aaee29",
    "Gr-NMC811_Co25_cha_1.mat": "a9211fd90c8a6380906605416e19afb2a153c35cd596c257d6b8e14e163d0558",
    "Gr-NMC811_Co25_cha_2.mat": "d98eeb3c94a1dd5d83082599a63018193c018c99b4a5f7e415b82df40a276a85",
    "Gr-NMC811_Co25_cha_3.mat": "849e4f8eb8bb097563f1a1f22218518835a05e0d44742ce067324fd1fe503875",
}

# The three losses the simulation imposes on a cell, in the files' order, and
# the capacity loss they cause. All in percent.
LOSSES: tuple[str, ...] = ("lithium_loss", "positive_loss", "negative_loss")

# What can end a cell's life, one for each loss. "negative" counts the lithium
# that plates onto a shrunken negative electrode and stays lost.
CAUSES: tuple[str, ...] = ("lithium", "positive", "negative")

# What the playground says about the sub-dataset.
SUBSET_DESCRIPTION: dict[str, dict[str, object]] = {
    "NMC811": {"positive": "NMC811", "negative": "graphite", "charge": "C/25",
               "paths": 142_216, "curves": 705_688},
}

# The simulated cell: negative over positive electrode capacity, and the offset
# between the electrodes in percent (Dubarry & Beck, 2021, Table A1).
_LOADING_RATIO = 0.9
_OFFSET = 10.0

# ASSUMPTION A-55: end of life at 20 % lost capacity, one check-up every 200
# cycles, and cells with at least three check-ups before it. Written up in
# docs/assumptions/A-55.md.
END_OF_LIFE_LOSS = 20.0
CHECKUP_EVERY = 200
MIN_CHECKUPS = 3

# ASSUMPTION A-57: the share of the plated lithium that stays lost, by the
# file's level of "plating reversibility". Level 3 is left out: the file takes
# off 1.5 times the lithium that plated. Written up in docs/assumptions/A-57.md.
_LITHIUM_KEPT_BY_PLATING: dict[int, float] = {1: 0.0, 2: 0.5}

# ASSUMPTION A-57: the test cells age at rates no training cell has. Levels 2,
# 5 and 8 of each of the three linear rates are the test's; a cell mixing test
# and training levels is in neither set.
_TEST_LEVELS = (2, 5, 8)
# ASSUMPTION A-57: no curve is simulated beyond 85 % of any loss. A path that
# goes further keeps a curve that no longer fits its losses, so a cell that does
# so before its end of life is left out.
_LARGEST_LOSS = 85.0
_RATE_COLUMNS = (0, 3, 5)          # p1, p4 and p6: lithium, positive, negative

# The voltages every curve is reduced at, 10 mV apart, and the unit the charge
# between two of them is stored in: 1/500 of a percent of the fresh capacity.
_FINE_EDGES = np.round(np.arange(2.75, 4.3201, 0.01), 2)
_CHARGE_UNIT = 500

# How far ahead a life without one of its causes is followed, in cycles.
LONGEST_LIFE = 6000
_LIFE_STEP = 25

# Changes whenever what is computed from the files changes, so that tables made
# by older code are never reused.
_REDUCTION_VERSION = 1


class BatteryData(CMAPSSData):
    """The battery cells as the tables the pipeline reads, and the answer key beside them.

    ``train`` and ``test`` hold cell, cycle, the charge in the 14 voltage
    windows, the three losses LLI, LAMPE and LAMNE, and the label ``rul``. A run
    reads the windows or the losses, never both (A-54, A-59). ``losses`` holds
    the losses of the simulated curve nearest to each check-up, ``cells`` one row per cell with
    its life and what ended it, ``shifts`` how much charge each cause moved into
    or out of each window since the cell was fresh (check-up, window, cause), and
    ``curves`` the charge every 10 mV at each check-up. The last four are for
    checking and drawing explanations and must never be joined to what the
    network sees. Their rows are the rows of ``train`` followed by ``test``.
    """

    def __init__(
        self,
        subset: str,
        train: pd.DataFrame,
        test: pd.DataFrame,
        test_rul: pd.Series,
        losses: pd.DataFrame,
        cells: pd.DataFrame,
        shifts: np.ndarray,
        curves: np.ndarray,
        diagnostics: dict[str, object],
    ) -> None:
        super().__init__(subset=subset, train=train, test=test, test_rul=test_rul)
        self.losses = losses
        self.cells = cells
        self.shifts = shifts
        self.curves = curves
        self.diagnostics = diagnostics


@dataclass(frozen=True)
class SimulatedCurves:
    """Every simulated charge curve: the charge between neighbouring voltages, and the losses behind it."""

    charge: np.ndarray             # (curves, 157), in 1/500 percent of the fresh capacity
    losses: np.ndarray             # (curves, 4): lithium, positive, negative, capacity loss


# -- the raw files ---------------------------------------------------------


def find_battery_files(data_dir: str | Path, names: Iterable[str] = tuple(FILES)) -> dict[str, Path]:
    """The .mat files, found by name anywhere under ``data_dir``."""
    data_dir = Path(data_dir)
    found = {name: next(iter(sorted(data_dir.rglob(name))), None) for name in names}
    missing = [name for name, path in found.items() if path is None]
    if missing:
        raise FileNotFoundError(
            f"The battery file(s) {missing} are not under {data_dir}.\n\n"
            "They are not included in this repository. Download the record "
            "'Graphite//NMC synthetic V vs. Q & duty cycle datasets':\n\n"
            f"    {DOWNLOAD_URL}\n\n"
            "and either put its files into data/raw/battery/ or name their folder:\n\n"
            '    python scripts/prepare_data.py --subset NMC811 --data-dir "<that folder>"'
        )
    return {name: path for name, path in found.items() if path is not None}


def _check_published(files: dict[str, Path]) -> None:
    """Refuse a file whose checksum is not the one its record publishes."""
    for name, path in files.items():
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 22), b""):
                digest.update(block)
        if digest.hexdigest() != FILES[name]:
            raise ValueError(
                f"{path} is not the published file: its SHA-256 differs from the record's. "
                "It may be cut short; download it again.")


def _reduce_curves(voltages: np.ndarray) -> np.ndarray:
    """The charge each curve takes up between neighbouring voltages of the 10 mV grid.

    ``voltages`` holds one curve per row: the voltage at every 0.1 % of the fresh
    capacity, and nothing after the curve's end.
    """
    grid = np.arange(voltages.shape[1]) / 10.0
    charge = np.zeros((len(voltages), len(_FINE_EDGES) - 1), dtype=np.uint16)
    for row, curve in enumerate(voltages):
        length = int(np.isfinite(curve).sum())
        if length < 2 or not np.isfinite(curve[:length]).all():
            raise ValueError(f"Simulated curve {row} is empty or has a gap.")
        cumulative = np.interp(_FINE_EDGES, curve[:length], grid[:length],
                               left=0.0, right=grid[length - 1])
        charge[row] = np.diff(np.round(cumulative * _CHARGE_UNIT).astype(np.int64))
    return charge


def load_curves(
    data_dir: str | Path | None = None, cache_dir: str | Path | None = None,
) -> SimulatedCurves:
    """Every simulated curve, from the table kept in data/processed/battery/ or from the raw files."""
    cache = (Path(cache_dir) if cache_dir is not None
             else processed_data_dir() / "battery") / "NMC811_curves.npz"
    if cache.is_file():
        with np.load(cache) as kept:
            return SimulatedCurves(kept["charge"], kept["losses"])
    if data_dir is None:
        raise FileNotFoundError(f"{cache} is not there, and no folder with the raw files was named.")
    from scipy.io import loadmat

    files = find_battery_files(data_dir, [name for name in FILES if name != DUTY_FILE])
    _check_published(files)
    parts = []
    for number in (1, 2, 3):
        logger.info("Reducing the simulated charge curves, file %d of 3.", number)
        name = f"volt_part{number}"
        part = loadmat(files[f"Gr-NMC811_Co25_cha_{number}.mat"], variable_names=[name])[name]
        parts.append(_reduce_curves(part.T))
        del part
    losses = loadmat(files["Gr-NMC811_Co25_cha_1.mat"], variable_names=["pathinfo"])["pathinfo"]
    curves = SimulatedCurves(np.concatenate(parts), losses.astype(np.float32))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, charge=curves.charge, losses=curves.losses)
    return curves


def equal_charge_edges(curves: SimulatedCurves, windows: int = 14) -> tuple[float, ...]:
    """The voltages that cut the fresh cell's curve into windows of equal charge, to the nearest 10 mV."""
    # ASSUMPTION A-54: a rule and no hand-picked voltage, so no border is chosen
    # with the answer key in view. Written up in docs/assumptions/A-54.md.
    fresh = np.concatenate([[0.0], np.cumsum(curves.charge[0]) / _CHARGE_UNIT])
    inner = [round(float(np.interp(fresh[-1] * k / windows, fresh, _FINE_EDGES)), 2)
             for k in range(1, windows)]
    return (float(_FINE_EDGES[0]), *inner, float(_FINE_EDGES[-1]))


def window_charges(charge: np.ndarray) -> np.ndarray:
    """The charge in the 14 voltage windows, in percent of the fresh capacity, from the 10 mV table."""
    cuts = np.searchsorted(_FINE_EDGES, np.asarray(BATTERY_WINDOW_EDGES) - 1e-6)
    return np.stack([charge[..., low:high].sum(axis=-1) / _CHARGE_UNIT
                     for low, high in pairwise(cuts)], axis=-1).astype(np.float32)


def cause_fingerprints(data: BatteryData) -> pd.DataFrame:
    """How far each cause moves each window: one row per cause, in spreads of the training check-ups.

    Averaged over the training cells one cause clearly ended, at their last
    check-up. The expected ranking of A-58: no network and no test cell enters.
    """
    symbols = list(BATTERY_SENSOR_SYMBOLS)
    train = data.train
    last = (train.groupby(UNIT_COL)[CYCLE_COL].transform("max") == train[CYCLE_COL]).to_numpy()
    cells = data.cells.set_index(UNIT_COL).loc[train[UNIT_COL]]
    spread = train[symbols].to_numpy().std(axis=0)
    rows = {}
    for index, cause in enumerate(CAUSES):
        chosen = last & cells["clear"].to_numpy() & (cells["cause"] == cause).to_numpy()
        rows[cause] = np.abs(data.shifts[:len(train)][chosen][:, :, index]).mean(axis=0) / spread
    return pd.DataFrame(rows, index=symbols).T


# -- the simulation's own rules -------------------------------------------


def losses_over_time(
    levels: np.ndarray, cycles: np.ndarray, parameters: dict[str, np.ndarray],
    active: tuple[bool, bool, bool] = (True, True, True),
) -> np.ndarray:
    """The three losses of each cell at each cycle, from the simulation's equations.

    ``active`` switches each cause on or off. Returns (cells, cycles, losses).
    """
    index = np.atleast_2d(levels).astype(int) - 1
    time = np.asarray(cycles, dtype=float)[None, :]

    def value(name: str) -> np.ndarray:
        return parameters[name].astype(float)[index[:, int(name[1]) - 1]][:, None]

    # Dubarry & Beck (2021), Equation A1: a linear and an exponential part; the
    # exponential part of the lithium loss starts after a delay.
    late = np.clip(time - value("p3"), 0.0, None)
    lithium = value("p1") * time + np.expm1(np.minimum(late / value("p2"), 50.0))
    positive = value("p4") * time + np.expm1(np.minimum(time / value("p5"), 50.0))
    negative = value("p6") * time + np.expm1(np.minimum(time / value("p7"), 50.0))
    lithium, positive, negative = (
        loss * on for loss, on in zip((lithium, positive, negative), active, strict=True))
    # Equations A2 and A3: once the negative electrode has lost more than the
    # threshold, lithium plates, and part of it stays lost. The paper prints the
    # positive electrode in A3; the file follows the negative one (A-57).
    threshold = 100 - (100 - positive) / (100 * _LOADING_RATIO - positive) * (100 - _OFFSET - lithium)
    stays_lost = np.array([_LITHIUM_KEPT_BY_PLATING.get(int(level) + 1, np.nan)
                           for level in index[:, 7]])[:, None]
    return np.stack([lithium + stays_lost * np.clip(negative - threshold, 0.0, None),
                     positive, negative], axis=-1)


def cell_losses(
    cells: pd.DataFrame, units: np.ndarray, cycles: np.ndarray,
    active: tuple[bool, bool, bool] = (True, True, True),
) -> np.ndarray:
    """LLI, LAMPE and LAMNE of some cells at some cycles, with each cause switched on or off.

    ``cells`` is the table of that name, which holds every cell's eight
    parameters. Returns (check-ups, losses), the published LLIeq, LAMPEeq and
    LAMNEeq when every cause is on.
    """
    table = cells.set_index(UNIT_COL)
    parameters, levels = {}, []
    for n in range(1, 8):
        parameters[f"p{n}"], index = np.unique(table[f"p{n}"].to_numpy(), return_inverse=True)
        levels.append(index + 1)
    # p8 is how much of the plated lithium comes back, 100 % at level 1 and 50 % at level 2.
    levels.append(table["p8"].map({100: 1, 50: 2}).to_numpy())
    times, at = np.unique(cycles, return_inverse=True)
    rows = table.index.get_indexer(units)
    return losses_over_time(np.stack(levels, axis=1), times, parameters, active)[rows, at]


class _LocalMap:
    """Reads a value between the simulated curves: a plane fitted through the 12 nearest ones."""

    def __init__(self, losses: np.ndarray) -> None:
        from scipy.spatial import cKDTree

        self.points = losses[:, :3].astype(float)
        self.tree = cKDTree(self.points)

    def __call__(self, where: np.ndarray, values: np.ndarray, block: int = 40_000) -> np.ndarray:
        values = values.reshape(len(self.points), -1)
        result = np.empty((len(where), values.shape[1]))
        for start in range(0, len(where), block):
            at = where[start:start + block]
            distance, near = self.tree.query(at, k=12, workers=-1)
            weight = np.clip(1 - (distance / (distance[:, -1:] + 1e-9)) ** 2, 1e-3, None)[..., None]
            design = np.concatenate(
                [np.ones((*near.shape, 1)), self.points[near] - at[:, None, :]], axis=2)
            left = np.einsum("nki,nkj->nij", design * weight, design) + 1e-8 * np.eye(4)
            right = np.einsum("nki,nkm->nim", design * weight, values[near])
            result[start:start + block] = np.linalg.solve(left, right)[:, 0]
        return result


def _life(losses: np.ndarray, cycles: np.ndarray, capacity: _LocalMap, loss: np.ndarray) -> np.ndarray:
    """The cycle at which each cell has lost 20 % of its capacity, or infinity within ``cycles``."""
    beyond = losses[..., :2].max(axis=-1) > _LARGEST_LOSS
    lost = capacity(np.clip(losses, 0, _LARGEST_LOSS).reshape(-1, 3), loss)[:, 0].reshape(losses.shape[:2])
    lost = np.where(beyond, 100.0, lost)
    ended = lost >= END_OF_LIFE_LOSS
    at, row = np.maximum(ended.argmax(axis=1), 1), np.arange(len(losses))
    before, after = lost[row, at - 1], lost[row, at]
    crossing = cycles[at - 1] + (END_OF_LIFE_LOSS - before) / (after - before) * (cycles[at] - cycles[at - 1])
    return np.where(ended.any(axis=1), crossing, np.inf)


# -- the tables ------------------------------------------------------------


def _table_paths(cache_dir: Path, subset: str) -> dict[str, Path]:
    return {"checkups": cache_dir / f"{subset}_checkups.csv",
            "losses": cache_dir / f"{subset}_losses.csv",
            "cells": cache_dir / f"{subset}_cells.csv",
            "shifts": cache_dir / f"{subset}_shifts.npz",
            "curves": cache_dir / f"{subset}_checkup_curves.npz",
            "source": cache_dir / f"{subset}_source.json"}


def battery_tables(
    subset: str, cache_dir: str | Path | None = None, *, sensor_set: str = "battery",
) -> list[Path]:
    """The prepared tables a battery run reads, whose checksums go into its record."""
    folder = Path(cache_dir) if cache_dir is not None else processed_data_dir() / "battery"
    paths = _table_paths(folder, subset)
    # The three losses are worked out from each cell's parameters in the cells' table.
    return [paths["checkups"], paths["source"], *([paths["cells"]] if sensor_set == "losses" else [])]


def _recipe() -> dict[str, object]:
    """Everything the prepared tables depend on; tables made by another recipe are made again."""
    return {"reduction_version": _REDUCTION_VERSION, "window_edges": list(BATTERY_WINDOW_EDGES),
            "end_of_life_loss": END_OF_LIFE_LOSS, "checkup_every": CHECKUP_EVERY,
            "min_checkups": MIN_CHECKUPS, "test_levels": list(_TEST_LEVELS), "files": FILES}


def _prepare(data_dir: Path, cache_dir: Path, subset: str) -> None:
    """Build the prepared tables from the raw files; takes a few minutes, once."""
    from scipy.io import loadmat

    files = find_battery_files(data_dir, [DUTY_FILE])
    _check_published(files)
    curves = load_curves(data_dir, cache_dir)
    expected = equal_charge_edges(curves)
    if not np.allclose(expected, BATTERY_WINDOW_EDGES):
        raise ValueError(f"The voltage windows in data/sensors/ are not the equal-charge ones {expected}.")

    duty = loadmat(files[DUTY_FILE])
    parameters = {f"p{n}": duty[f"p{n}"].ravel() for n in range(1, 9)}
    levels = duty["key"].astype(int)
    checked = duty["cyc"].ravel().astype(int)
    columns = np.flatnonzero(checked % CHECKUP_EVERY == 0)
    cycles = checked[columns]
    lost = np.where(np.isnan(duty["QL"]), 100.0, duty["QL"])[:, columns]
    number = np.where(np.isnan(duty["Vi"]), 0, duty["Vi"]).astype(np.int64)[:, columns] - 1

    possible = np.isin(levels[:, 7], list(_LITHIUM_KEPT_BY_PLATING))
    after = (lost >= END_OF_LIFE_LOSS).argmax(axis=1)     # the first check-up past end of life
    row = np.arange(len(lost))
    life = cycles[after - 1] + (END_OF_LIFE_LOSS - lost[row, after - 1]) / (
        lost[row, after] - lost[row, after - 1]) * CHECKUP_EVERY
    # The published losses must follow the equations the answer key is built on.
    sample = np.flatnonzero(possible)[::97]
    recomputed = losses_over_time(levels[sample], cycles, parameters)
    for loss, name in enumerate(("LLIeq", "LAMPEeq", "LAMNEeq")):
        published = duty[name][sample][:, columns]
        alive = lost[sample] < 70
        if np.abs(published - recomputed[..., loss])[alive].max() > 1e-3:
            raise ValueError(f"The file's {name} does not follow the simulation's equations.")

    stated = np.nanmax([np.nan_to_num(duty[name][:, columns], nan=np.inf)
                        for name in ("LLIeq", "LAMPEeq", "LAMNEeq")], axis=0)
    before_end = np.arange(len(cycles))[None, :] < after[:, None]
    simulated = np.where(before_end, stated, 0.0).max(axis=1) <= _LARGEST_LOSS

    held_out = np.isin(levels[:, _RATE_COLUMNS], _TEST_LEVELS)
    split = np.where(held_out.all(axis=1), "test", np.where(held_out.any(axis=1), "", "train"))
    # What a network can see of a cell ends with the check-up after its end of
    # life, so cells that are alike up to there are one cell (A-57).
    seen = np.where(np.arange(len(cycles))[None, :] <= after[:, None], number, -1)
    counts: dict[str, object] = {"paths": len(levels), "plating_possible": int(possible.sum())}
    chosen: list[np.ndarray] = []
    for name in ("train", "test"):
        members = np.flatnonzero(possible & (split == name))
        _, first = np.unique(seen[members], axis=0, return_index=True)
        different = members[np.sort(first)]
        long_enough = different[after[different] >= MIN_CHECKUPS]
        kept = long_enough[simulated[long_enough]]
        counts[name] = {"paths": len(members), "different": len(different),
                        "long_enough": len(long_enough), "kept": len(kept)}
        chosen.append(kept)
    cells = np.concatenate(chosen)

    where = np.concatenate([np.full(after[c], c) for c in cells])
    step = np.concatenate([np.arange(after[c]) for c in cells])
    curve = number[where, step]
    windows = window_charges(curves.charge[curve])
    checkups = pd.DataFrame(windows, columns=list(BATTERY_SENSOR_SYMBOLS)).round(3)
    checkups.insert(0, CYCLE_COL, cycles[step])
    checkups.insert(0, UNIT_COL, where + 1)             # the path's number in the published file
    checkups["rul"] = np.round(life[where] - cycles[step]).astype(int)
    checkups["split"] = split[where]
    losses = pd.DataFrame(curves.losses[curve], columns=[*LOSSES, "capacity_loss"]).round(4)
    losses.insert(0, CYCLE_COL, cycles[step])
    losses.insert(0, UNIT_COL, where + 1)

    # The answer key. What ended a life: how many cycles longer the cell would
    # live with one cause switched off. What moved a window: its shift since the
    # cell was fresh, shared among the causes by their Shapley values.
    logger.info("Working out what ended each of the %d cells' lives.", len(cells))
    read = _LocalMap(curves.losses)
    ahead = np.arange(0, LONGEST_LIFE + 1, _LIFE_STEP)
    lives = {}
    for label, active in (("all", (True, True, True)), ("lithium", (False, True, True)),
                          ("positive", (True, False, True)), ("negative", (True, True, False))):
        lives[label] = np.concatenate([
            _life(losses_over_time(levels[cells[s:s + 400]], ahead, parameters, active),
                  ahead, read, curves.losses[:, 3])
            for s in range(0, len(cells), 400)])
    table = pd.DataFrame({UNIT_COL: cells + 1, "split": split[cells], "life": life[cells].round(1),
                          "life_from_equations": lives["all"].round(1)})
    for cause in CAUSES:
        table[f"gain_{cause}"] = (np.minimum(lives[cause], LONGEST_LIFE) - lives["all"]).round(1)
    gains = table[[f"gain_{c}" for c in CAUSES]].to_numpy()
    table["cause"] = np.array(CAUSES)[gains.argmax(axis=1)]
    ranked = np.sort(gains, axis=1)
    table["clear"] = (ranked[:, 2] >= 2 * np.maximum(ranked[:, 1], 0)) & (ranked[:, 2] >= 50)
    for n in range(1, 9):
        table[f"p{n}"] = parameters[f"p{n}"][levels[cells][:, n - 1] - 1]

    all_windows = window_charges(curves.charge)
    values = {}
    for code in range(8):
        active = tuple(bool(code >> bit & 1) for bit in range(3))
        at = np.concatenate([
            losses_over_time(levels[[c]], cycles[:after[c]], parameters, active)[0] for c in cells])
        values[active] = read(np.clip(at, 0, _LARGEST_LOSS), all_windows)
    shifts = np.zeros((len(where), len(BATTERY_SENSOR_SYMBOLS), 3))
    for cause in range(3):
        others = [k for k in range(3) if k != cause]
        for first in (False, True):
            for second in (False, True):
                without = [False] * 3
                without[others[0]], without[others[1]] = first, second
                with_it = list(without)
                with_it[cause] = True
                share = 1 / 3 if first == second else 1 / 6
                shifts[..., cause] += share * (values[tuple(with_it)] - values[tuple(without)])

    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = _table_paths(cache_dir, subset)
    checkups.to_csv(paths["checkups"], index=False)
    losses.to_csv(paths["losses"], index=False)
    table.to_csv(paths["cells"], index=False)
    np.savez_compressed(paths["shifts"], shifts=shifts.astype(np.float32))
    np.savez_compressed(paths["curves"], charge=curves.charge[curve])
    paths["source"].write_text(json.dumps({**_recipe(), "counts": counts}, indent=2), encoding="utf-8")


def load_battery_subset(
    subset: str = "NMC811", *, data_dir: str | Path, cache_dir: str | Path | None = None,
) -> BatteryData:
    """The battery cells, one row per check-up, from the prepared tables or, the first time, the raw files."""
    if subset not in BATTERY.subsets:
        raise ValueError(f"subset must be one of {list(BATTERY.subsets)}, got {subset!r}.")
    folder = Path(cache_dir) if cache_dir is not None else processed_data_dir() / "battery"
    paths = _table_paths(folder, subset)
    recipe = json.loads(json.dumps(_recipe()))
    source = json.loads(paths["source"].read_text(encoding="utf-8")) if paths["source"].is_file() else {}
    if ({key: source.get(key) for key in recipe} != recipe
            or not all(path.is_file() for path in paths.values())):
        _prepare(Path(data_dir), folder, subset)
        source = json.loads(paths["source"].read_text(encoding="utf-8"))

    checkups, cells = pd.read_csv(paths["checkups"]), pd.read_csv(paths["cells"])
    checkups[list(BATTERY_LOSS_SYMBOLS)] = cell_losses(
        cells, checkups[UNIT_COL].to_numpy(), checkups[CYCLE_COL].to_numpy()).round(4)
    train = checkups[checkups["split"] == "train"].drop(columns="split").reset_index(drop=True)
    test = checkups[checkups["split"] == "test"].drop(columns="split").reset_index(drop=True)
    test_rul = test.groupby(UNIT_COL)["rul"].last().astype(int)
    test_rul.name = "rul_at_last_cycle"
    with np.load(paths["shifts"]) as kept:
        shifts = kept["shifts"]
    with np.load(paths["curves"]) as kept:
        curves = kept["charge"]
    counts = source["counts"]
    logger.info("Loaded %s: %d check-ups of %d training cells, %d check-ups of %d test cells.",
                subset, len(train), train[UNIT_COL].nunique(), len(test), test[UNIT_COL].nunique())
    return BatteryData(subset=subset, train=train, test=test, test_rul=test_rul,
                       losses=pd.read_csv(paths["losses"]), cells=cells,
                       shifts=shifts, curves=curves, diagnostics={"files": sorted(FILES), "counts": counts})
