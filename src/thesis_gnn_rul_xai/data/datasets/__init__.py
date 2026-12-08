"""The three datasets the pipeline can read, and every fact that differs between them, in one place.

Read README.md in this folder. It explains why these facts live together, what
each field means, and where each value comes from.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

__all__ = [
    "BATTERY",
    "CMAPSS",
    "DATASETS",
    "DATASET_KEYS",
    "NCMAPSS",
    "DatasetKey",
    "DatasetSpec",
    "dataset_of_subset",
    "dataset_spec",
]

# The names a configuration may give the dataset.
DatasetKey = Literal["cmapss", "ncmapss", "battery"]


@dataclass(frozen=True)
class DatasetSpec:
    """What the pipeline must know about one dataset before it reads a single file.

    Every later stage asks this object instead of testing the dataset's name, so
    adding a dataset means adding one of these and its reader, not searching the
    code for every place that assumed C-MAPSS.
    """

    key: DatasetKey
    label: str
    subsets: tuple[str, ...]
    default_subset: str
    # The sensor sets a run of this dataset may choose, the first the default.
    sensor_sets: tuple[str, ...]
    # The sensor graphs a run of this dataset may choose, the first the default.
    graphs: tuple[str, ...]
    # The sensor rescalings a run of this dataset may choose, the first the default.
    normalizations: tuple[str, ...]
    # "last": a test engine contributes its last complete window only, because
    # its history stops before failure and one label is published for it.
    # "all": every window of a test engine is scored, because its history runs
    # to failure and every row carries a label.
    test_windows: Literal["last", "all"]
    # True when the readings are rescaled as if flown under one condition,
    # because the flight conditions are themselves inputs of the network.
    single_condition: bool
    # The document every fact above was read from.
    source: str
    # What one unit is called, "engine" or "cell", and one row of its history.
    unit: str = "engine"
    step: str = "cycle"
    # The preprocessing settings whose default is another value for this
    # dataset than for C-MAPSS, by their names in config.py.
    defaults: Mapping[str, Any] = field(default_factory=dict)
    # For a dataset whose sensor sets differ in their graphs: the graphs of each
    # set, its default first. Empty where every graph fits every set.
    set_graphs: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def graphs_for(self, sensor_set: str) -> tuple[str, ...]:
        """The graphs one sensor set can be given, its default first."""
        return self.set_graphs.get(sensor_set, self.graphs)


# ASSUMPTION A-44 decides the two C-MAPSS sensor sets and A-19, A-27, A-41 and
# A-45 the graphs; nothing here changes them. Written up in docs/assumptions/.
CMAPSS = DatasetSpec(
    key="cmapss",
    label="C-MAPSS",
    subsets=("FD001", "FD002", "FD003", "FD004"),
    default_subset="FD001",
    sensor_sets=("paper", "common"),
    graphs=("physics", "complete", "correlation", "random", "rewired", "zhou", "ren"),
    normalizations=("zscore", "minmax_per_condition", "minmax_global"),
    test_windows="last",
    single_condition=False,
    source="Saxena et al. (2008); Wen et al. (2026), Table 5",
)

# ASSUMPTION A-47: N-CMAPSS gives the network its 14 measured sensors and its 4
# flight conditions, 18 nodes, and nothing else; the health parameters and the
# health-state flag are kept aside as the answer key for the explanations. The
# default graph encodes no engineering knowledge, every node joined to every
# other; the strongest correlations on the training units are the second
# choice. Written up in docs/assumptions/A-47.md.
# ASSUMPTION A-50: the third choice is the graph Zhou et al. (2027, Table 2 and
# Eqs. 2 to 16) build from engine physics for N-CMAPSS as well as C-MAPSS,
# drawn here on the 18 inputs. Written up in docs/assumptions/A-50.md.
# ASSUMPTION A-49: its test units run to failure, so every window of a test unit
# is scored, and the readings are rescaled as one condition because the flight
# conditions are inputs. Written up in docs/assumptions/A-49.md.
NCMAPSS = DatasetSpec(
    key="ncmapss",
    label="N-CMAPSS",
    # Table 2 of Arias Chao et al. (2021) lists DS01 to DS08; its footnote 1
    # says DS08 comes as five files, DS08a to DS08e.
    subsets=("DS01", "DS02", "DS03", "DS04", "DS05", "DS06", "DS07",
             "DS08a", "DS08b", "DS08c", "DS08d", "DS08e"),
    default_subset="DS01",
    sensor_sets=("ncmapss",),
    graphs=("complete", "correlation", "zhou"),
    normalizations=("zscore", "minmax_global"),
    test_windows="all",
    single_condition=True,
    source="Arias Chao et al. (2021), Data 6(1), 5",
)

# ASSUMPTION A-59: the simulated cells of Dubarry & Beck (2021), graphite
# against NMC811. A cell is a unit, a check-up is a row, and the three graph
# nodes are the three losses that cost a cell its capacity. Written up in
# docs/assumptions/A-59.md.
# ASSUMPTION A-60: the default graph joins the losses the simulation's plating
# equations join. Written up in docs/assumptions/A-60.md.
# ASSUMPTION A-54, A-56: the first design, kept for its stored runs: the charge
# in 14 voltage windows, each joined to its neighbours.
BATTERY = DatasetSpec(
    key="battery",
    label="Battery cells",
    subsets=("NMC811",),
    default_subset="NMC811",
    sensor_sets=("losses", "battery"),
    graphs=("plating", "complete", "correlation", "voltage"),
    set_graphs={"losses": ("plating", "complete"),
                "battery": ("voltage", "correlation", "complete")},
    normalizations=("zscore", "minmax_global"),
    test_windows="all",
    single_condition=True,
    source="Dubarry & Beck (2021), Energies 14(9), 2371",
    unit="cell",
    step="check-up",
    # ASSUMPTION A-55: three check-ups per window, no smoothing, because the
    # simulated curves carry no measurement noise, and a label ceiling no label
    # reaches. Written up in docs/assumptions/A-55.md.
    defaults={"window_size": 3, "smoothing_alpha": None, "rul_max": 2500},
)

DATASETS: dict[str, DatasetSpec] = {spec.key: spec for spec in (CMAPSS, NCMAPSS, BATTERY)}
DATASET_KEYS: tuple[str, ...] = tuple(DATASETS)


def dataset_spec(key: str) -> DatasetSpec:
    """The facts of one dataset by its key, "cmapss", "ncmapss" or "battery"."""
    try:
        return DATASETS[key]
    except KeyError as exc:
        raise ValueError(f"dataset must be one of {list(DATASETS)}, got {key!r}.") from exc


def dataset_of_subset(subset: str) -> str:
    """The key of the dataset a sub-dataset belongs to, such as "cmapss" for FD001."""
    for spec in DATASETS.values():
        if subset in spec.subsets:
            return spec.key
    known = [s for spec in DATASETS.values() for s in spec.subsets]
    raise ValueError(f"Unknown sub-dataset {subset!r}. Known sub-datasets: {known}.")


# Checks that run the moment this file is imported.
_names = [name for _spec in DATASETS.values() for name in _spec.subsets]
assert len(_names) == len(set(_names)), "A sub-dataset name may belong to one dataset only."
for _spec in DATASETS.values():
    assert _spec.default_subset in _spec.subsets, f"{_spec.key}: the default sub-dataset must be offered."
