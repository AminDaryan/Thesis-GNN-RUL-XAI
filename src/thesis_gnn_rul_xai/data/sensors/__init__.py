"""Names the 21 C-MAPSS sensors, the 18 N-CMAPSS inputs and the 14 voltage windows of the battery cells, and holds every named set a run can be given.

The order of those lists must not change. The sensor graph is stored as a plain
grid of numbers, so its rows are matched to sensors by position alone;
reordering a list would quietly connect the wrong sensors together.

Read README.md in this folder. It explains everything this file does, and the
two things we found out about the paper's own choice of sensors.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

import pandas as pd

__all__ = [
    "BATTERY_LOSSES",
    "BATTERY_LOSS_SYMBOLS",
    "BATTERY_SENSOR_SYMBOLS",
    "BATTERY_WINDOWS",
    "COMMON_SENSOR_SYMBOLS",
    "CYCLE_COL",
    "NCMAPSS_FLIGHT_CONDITIONS",
    "NCMAPSS_MEASUREMENTS",
    "NCMAPSS_SENSOR_SYMBOLS",
    "OP_SETTING_COLS",
    "PAPER_EXCLUDED_SYMBOLS",
    "PAPER_SENSOR_COLUMNS",
    "PAPER_SENSOR_SYMBOLS",
    "RAW_COLUMNS",
    "SENSORS",
    "SENSOR_COLS",
    "SENSOR_SET_SYMBOLS",
    "UNIT_COL",
    "NcmapssSignal",
    "SensorInfo",
    "VoltageWindow",
    "column_to_symbol",
    "dataset_of_sensor_set",
    "detect_uninformative_sensors",
    "sensor_columns",
    "sensor_symbols",
    "symbol_to_column",
]

# The column that says which engine a row belongs to.
UNIT_COL = "unit"

# The column that counts flight cycles.
CYCLE_COL = "cycle"

# The three columns describing how the aircraft was being flown.
OP_SETTING_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]

# The 21 sensor columns, in the order they appear in the file.
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]

# All 26 column names of a raw file, in file order.
RAW_COLUMNS = [UNIT_COL, CYCLE_COL, *OP_SETTING_COLS, *SENSOR_COLS]


@dataclass(frozen=True)
class SensorInfo:
    """What one sensor is. README.md in this folder explains the units."""

    index: int
    symbol: str
    description: str
    unit: str
    station: str

    @property
    def column(self) -> str:
        """The name of this sensor's column in a loaded table."""
        return f"sensor_{self.index}"


# All 21 sensors. The names, descriptions and units come from Table 2 of
# Wen et al. (2026), which in turn follows Saxena et al. (2008).
SENSORS: tuple[SensorInfo, ...] = (
    SensorInfo(1, "T2", "Total temperature at fan inlet", "degR", "Fan inlet"),
    SensorInfo(2, "T24", "Total temperature at LPC outlet", "degR", "LPC outlet"),
    SensorInfo(3, "T30", "Total temperature at HPC outlet", "degR", "HPC outlet"),
    SensorInfo(4, "T50", "Total temperature at LPT outlet", "degR", "LPT outlet"),
    SensorInfo(5, "P2", "Pressure at fan inlet", "psia", "Fan inlet"),
    SensorInfo(6, "P15", "Total pressure in bypass duct", "psia", "Bypass duct"),
    SensorInfo(7, "P30", "Total pressure at HPC outlet", "psia", "HPC outlet"),
    SensorInfo(8, "Nf", "Physical fan speed", "rpm", "Fan shaft"),
    SensorInfo(9, "Nc", "Physical core speed", "rpm", "Core shaft"),
    SensorInfo(10, "epr", "Engine pressure ratio (P50/P2)", "-", "Engine overall"),
    SensorInfo(11, "Ps30", "Static pressure at HPC outlet", "psia", "HPC outlet"),
    SensorInfo(12, "phi", "Ratio of fuel flow to Ps30", "pps/psi", "Combustor"),
    SensorInfo(13, "NRf", "Corrected fan speed", "rpm", "Fan shaft"),
    SensorInfo(14, "NRc", "Corrected core speed", "rpm", "Core shaft"),
    SensorInfo(15, "BPR", "Bypass ratio", "-", "Bypass duct"),
    SensorInfo(16, "farB", "Burner fuel-air ratio", "-", "Combustor"),
    SensorInfo(17, "htBleed", "Bleed enthalpy", "-", "Bleed system"),
    SensorInfo(18, "Nf_dmd", "Demanded fan speed", "rpm", "Control"),
    SensorInfo(19, "PCNfR_dmd", "Demanded corrected fan speed", "rpm", "Control"),
    SensorInfo(20, "W31", "HPT coolant bleed", "lbm/s", "HPT cooling"),
    SensorInfo(21, "W32", "LPT coolant bleed", "lbm/s", "LPT cooling"),
)

# The 14 sensors Wen et al. (2026) keep, in the exact order of their Table 3.
# Do not reorder. The sensor graph is matched to this list by position, so a
# change here would quietly connect the wrong sensors together.
PAPER_SENSOR_SYMBOLS: tuple[str, ...] = (
    "T24", "T30", "T50", "P15", "P30", "Nf", "Nc",
    "Ps30", "phi", "NRf", "BPR", "htBleed", "W31", "W32",
)

# The 7 sensors Wen et al. (2026) drop.
#
# ASSUMPTION A-10: NRc is the seventh of them. Their Section 3.2.2 says seven
# sensors are removed and then names only six; NRc is the one sensor in their
# Table 2 that is missing from their Table 3 without being named. Explained in
# README.md in this folder; written up in docs/assumptions/A-10.md.
PAPER_EXCLUDED_SYMBOLS: tuple[str, ...] = (
    "T2", "P2", "epr", "NRc", "farB", "Nf_dmd", "PCNfR_dmd",
)

_SYMBOL_TO_SENSOR = {s.symbol: s for s in SENSORS}
_COLUMN_TO_SENSOR = {s.column: s for s in SENSORS}


def symbol_to_column(symbol: str) -> str:
    """Translate a sensor name such as "T24" into a column name, "sensor_2"."""
    try:
        return _SYMBOL_TO_SENSOR[symbol].column
    except KeyError as exc:
        raise KeyError(
            f"Unknown sensor symbol {symbol!r}. "
            f"Valid symbols are: {sorted(_SYMBOL_TO_SENSOR)}"
        ) from exc


def column_to_symbol(column: str) -> str:
    """Translate a column name such as "sensor_2" into a sensor name, "T24"."""
    try:
        return _COLUMN_TO_SENSOR[column].symbol
    except KeyError as exc:
        raise KeyError(
            f"Unknown sensor column {column!r}. "
            f"Valid columns are: {sorted(_COLUMN_TO_SENSOR)}"
        ) from exc


# The same 14 sensors, written as column names.
PAPER_SENSOR_COLUMNS: tuple[str, ...] = tuple(
    symbol_to_column(s) for s in PAPER_SENSOR_SYMBOLS
)

# ASSUMPTION A-44: the other set of 14, the one the other studies this project
# holds keep where they name their fourteen. It
# drops P15, the bypass-duct pressure that takes two values on FD001, and keeps
# NRc, the corrected core speed, which the paper drops. NRc sits in the place
# P15 holds in Table 3's order and every other sensor keeps its place, so a
# network given either set sees the thirteen shared sensors in the same
# positions. Written up in docs/assumptions/A-44.md.
COMMON_SENSOR_SYMBOLS: tuple[str, ...] = (
    "T24", "T30", "T50", "NRc", "P30", "Nf", "Nc",
    "Ps30", "phi", "NRf", "BPR", "htBleed", "W31", "W32",
)



@dataclass(frozen=True)
class NcmapssSignal:
    """One input of the N-CMAPSS network: a measured sensor or a flight condition.

    Its column in a loaded N-CMAPSS table is named by its symbol, such as "Wf".
    """

    symbol: str
    description: str
    unit: str
    # "w" for a flight condition (Table 4), "xs" for a measured sensor (Table 5).
    group: str


# The four flight conditions, the scenario descriptors w, in the order of
# Table 4 of Arias Chao et al. (2021), with its descriptions and units.
NCMAPSS_FLIGHT_CONDITIONS: tuple[NcmapssSignal, ...] = (
    NcmapssSignal("alt", "Altitude", "ft", "w"),
    NcmapssSignal("Mach", "Flight Mach number", "-", "w"),
    NcmapssSignal("TRA", "Throttle-resolver angle", "%", "w"),
    NcmapssSignal("T2", "Total temperature at fan inlet", "degR", "w"),
)

# The 14 measured sensors xs, in the order of Table 5 of Arias Chao et al.
# (2021), with its descriptions and units.
NCMAPSS_MEASUREMENTS: tuple[NcmapssSignal, ...] = (
    NcmapssSignal("Wf", "Fuel flow", "pps", "xs"),
    NcmapssSignal("Nf", "Physical fan speed", "rpm", "xs"),
    NcmapssSignal("Nc", "Physical core speed", "rpm", "xs"),
    NcmapssSignal("T24", "Total temperature at LPC outlet", "degR", "xs"),
    NcmapssSignal("T30", "Total temperature at HPC outlet", "degR", "xs"),
    NcmapssSignal("T48", "Total temperature at HPT outlet", "degR", "xs"),
    NcmapssSignal("T50", "Total temperature at LPT outlet", "degR", "xs"),
    NcmapssSignal("P15", "Total pressure in bypass-duct", "psia", "xs"),
    NcmapssSignal("P2", "Total pressure at fan inlet", "psia", "xs"),
    NcmapssSignal("P21", "Total pressure at fan outlet", "psia", "xs"),
    NcmapssSignal("P24", "Total pressure at LPC outlet", "psia", "xs"),
    NcmapssSignal("Ps30", "Static pressure at HPC outlet", "psia", "xs"),
    NcmapssSignal("P40", "Total pressure at burner outlet", "psia", "xs"),
    NcmapssSignal("P50", "Total pressure at LPT outlet", "psia", "xs"),
)

# ASSUMPTION A-47: the N-CMAPSS network is given the 14 measured sensors and
# the 4 flight conditions, 18 graph nodes, measured sensors first. Eq. 1 of
# Arias Chao et al. (2021) writes the sensor readings as a function of the
# flight conditions and the health parameters, so the flight conditions are
# what the network needs to tell wear from the way the aircraft was flown;
# the health parameters are kept aside as the answer key for the explanations.
# Written up in docs/assumptions/A-47.md.
NCMAPSS_SENSOR_SYMBOLS: tuple[str, ...] = tuple(
    s.symbol for s in (*NCMAPSS_MEASUREMENTS, *NCMAPSS_FLIGHT_CONDITIONS)
)


@dataclass(frozen=True)
class VoltageWindow:
    """One graph node of the battery network: the charge a cell takes up between two voltages.

    Its column in a loaded battery table is named by its symbol, such as "V4.02".
    """

    low: float
    high: float

    @property
    def symbol(self) -> str:
        """The window's name: V and the voltage it starts at."""
        return f"V{self.low:.2f}"

    @property
    def description(self) -> str:
        """What the window holds, in words."""
        return f"Charge taken up between {self.low:.2f} and {self.high:.2f} V"


# ASSUMPTION A-54: 14 windows that each hold the same share of a fresh cell's
# charge, their borders rounded to 10 mV; the first reaches down to the lowest
# voltage and the last up to the highest, so the 14 add up to the capacity.
# data/battery/ works the borders out from the fresh curve and refuses to run on
# any others. Written up in docs/assumptions/A-54.md.
BATTERY_WINDOW_EDGES: tuple[float, ...] = (
    2.75, 3.41, 3.48, 3.56, 3.62, 3.67, 3.72, 3.79, 3.87, 3.93, 3.98, 4.06, 4.11, 4.14, 4.32,
)
BATTERY_WINDOWS: tuple[VoltageWindow, ...] = tuple(
    VoltageWindow(low, high)
    for low, high in pairwise(BATTERY_WINDOW_EDGES)
)
BATTERY_SENSOR_SYMBOLS: tuple[str, ...] = tuple(w.symbol for w in BATTERY_WINDOWS)

# ASSUMPTION A-59: the three quantities whose growth costs a cell its capacity,
# named as the dataset's own readme names them. One LSTM and one graph node
# each. Written up in docs/assumptions/A-59.md.
BATTERY_LOSSES: dict[str, str] = {
    "LLI": "Lithium that no longer takes part, in percent",
    "LAMPE": "Positive electrode that no longer takes part, in percent",
    "LAMNE": "Negative electrode that no longer takes part, in percent",
}
BATTERY_LOSS_SYMBOLS: tuple[str, ...] = tuple(BATTERY_LOSSES)

# The sets a run can be given, by the name its settings use for each.
SENSOR_SET_SYMBOLS: dict[str, tuple[str, ...]] = {
    "paper": PAPER_SENSOR_SYMBOLS,
    "common": COMMON_SENSOR_SYMBOLS,
    "ncmapss": NCMAPSS_SENSOR_SYMBOLS,
    "battery": BATTERY_SENSOR_SYMBOLS,
    "losses": BATTERY_LOSS_SYMBOLS,
}

# The dataset each set's names belong to.
_SENSOR_SET_DATASET: dict[str, str] = {
    "paper": "cmapss",
    "common": "cmapss",
    "ncmapss": "ncmapss",
    "battery": "battery",
    "losses": "battery",
}


def sensor_symbols(sensor_set: str = "paper") -> tuple[str, ...]:
    """The sensor names of one named set, in the order the sensor graph's rows follow."""
    try:
        return SENSOR_SET_SYMBOLS[sensor_set]
    except KeyError as exc:
        raise ValueError(
            f"sensor_set must be one of {list(SENSOR_SET_SYMBOLS)}, got {sensor_set!r}."
        ) from exc


def dataset_of_sensor_set(sensor_set: str) -> str:
    """The dataset a named sensor set belongs to, "cmapss", "ncmapss" or "battery"."""
    sensor_symbols(sensor_set)  # refuses an unknown name with the full list
    return _SENSOR_SET_DATASET[sensor_set]


def sensor_columns(sensor_set: str = "paper") -> tuple[str, ...]:
    """The sensors of one named set as column names: "sensor_2" in C-MAPSS, the symbol itself elsewhere."""
    symbols = sensor_symbols(sensor_set)
    if dataset_of_sensor_set(sensor_set) != "cmapss":
        return symbols
    return tuple(symbol_to_column(s) for s in symbols)


# Checks that run the moment this file is imported. If one of them fails, the
# package contradicts itself and must not be used.
assert len(PAPER_SENSOR_SYMBOLS) == 14, "Table 3 defines exactly 14 sensors."
assert len(set(PAPER_SENSOR_SYMBOLS)) == 14, "Duplicate sensor in the kept set."
assert set(PAPER_SENSOR_SYMBOLS).isdisjoint(PAPER_EXCLUDED_SYMBOLS), (
    "A sensor cannot be both kept and excluded."
)
assert len(set(PAPER_SENSOR_SYMBOLS) | set(PAPER_EXCLUDED_SYMBOLS)) == 21, (
    "The kept and excluded sets together must cover all 21 sensors."
)
assert len(set(COMMON_SENSOR_SYMBOLS)) == 14, "The common set holds 14 different sensors."
assert [
    (paper, common) for paper, common in zip(PAPER_SENSOR_SYMBOLS, COMMON_SENSOR_SYMBOLS, strict=True)
    if paper != common
] == [("P15", "NRc")], "The common set must differ from Table 3's only by NRc in P15's place."
assert len(NCMAPSS_MEASUREMENTS) == 14, "Table 5 of Arias Chao et al. (2021) lists 14 measured sensors."
assert len(NCMAPSS_FLIGHT_CONDITIONS) == 4, "Table 4 of Arias Chao et al. (2021) lists 4 flight conditions."
assert len(set(NCMAPSS_SENSOR_SYMBOLS)) == 18, "The N-CMAPSS inputs hold 18 different names."
assert len(set(BATTERY_SENSOR_SYMBOLS)) == 14, "The battery network has 14 voltage windows, as the paper's has 14 sensors."
assert list(BATTERY_WINDOW_EDGES) == sorted(set(BATTERY_WINDOW_EDGES)), "The voltage windows rise without a gap."
assert set(SENSOR_SET_SYMBOLS) == set(_SENSOR_SET_DATASET), "Every sensor set names its dataset."


def detect_uninformative_sensors(
    frame: pd.DataFrame,
    *,
    relative_tolerance: float = 1e-9,
    min_distinct_values: int = 3,
    signals: Sequence[tuple[str, str]] | None = None,
) -> dict[str, list[str]]:
    """Find the sensors whose readings never really move.

    This only reports; it never changes which sensors are used. It exists so
    the paper's choice of sensors can be checked against the data itself.
    README.md in this folder explains the two tests it applies. ``signals``
    lists the (symbol, column) pairs to test; by default all 21 C-MAPSS sensors.
    """
    constant: list[str] = []
    low_resolution: list[str] = []
    informative: list[str] = []

    if signals is None:
        signals = [(sensor.symbol, sensor.column) for sensor in SENSORS]
    for symbol, column in signals:
        values = frame[column]
        value_range = float(values.max() - values.min())
        scale = max(abs(float(values.mean())), 1e-12)
        n_distinct = int(values.nunique())

        if value_range <= relative_tolerance * scale:
            constant.append(symbol)
        elif n_distinct < min_distinct_values:
            low_resolution.append(symbol)
        else:
            informative.append(symbol)

    return {
        "constant": sorted(constant),
        "low_resolution": sorted(low_resolution),
        "informative": sorted(informative),
    }
