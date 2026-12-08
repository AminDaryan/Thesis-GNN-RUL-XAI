"""Every setting that controls the preparation of the data, in one object.

It can be saved to and read back from a YAML file, so an experiment can be
changed without editing any code.

Read README.md in this folder. It explains what every setting below means,
what the defaults do, and which of them will catch you out.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import numbers
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

from .data.datasets import DATASETS, dataset_of_subset, dataset_spec

__all__ = [
    "NRC_CONNECTIONS",
    "SENSOR_GRAPHS",
    "SENSOR_SETS",
    "AdjacencyNormalization",
    "NormalizationMethod",
    "NrcConnections",
    "PreprocessingConfig",
    "SensorGraph",
    "SensorSet",
    "load_config",
    "settings_without_notes",
]

# The three ways of putting the sensors on a comparable scale. README.md.
NormalizationMethod = Literal["minmax_per_condition", "minmax_global", "zscore"]

# Which sensors the network is given. For C-MAPSS: the paper's own 14, which
# keep P15 and drop NRc, or the set the other studies this project holds keep
# where they name their fourteen, with NRc in P15's place (ASSUMPTION A-44).
# For N-CMAPSS: its 14 measured sensors and 4 flight conditions (ASSUMPTION
# A-47). data/sensors/ holds the names in each; data/datasets/ says which
# dataset takes which.
# For the battery cells: the charge taken up in 14 voltage windows (ASSUMPTION
# A-54).
# "losses" are the three losses that shrink a battery cell (ASSUMPTION A-59).
SensorSet = Literal["paper", "common", "ncmapss", "battery", "losses"]
SENSOR_SETS: tuple[str, ...] = ("paper", "common", "ncmapss", "battery", "losses")

# How NRc is joined in the engineering sensor graph of the common set
# (ASSUMPTION A-44): to Nc and to every sensor Nc is joined to, as Table 3
# joins the fan's corrected speed; or to those and to T24 as well, the
# temperature the data's corrected core speed is corrected by (finding F-25).
NrcConnections = Literal["like_nc", "like_nc_and_t24"]
NRC_CONNECTIONS: tuple[str, ...] = ("like_nc", "like_nc_and_t24")

# Which sensor graph to give the network: the paper's own; one where every
# sensor is connected to every other, which stands in for an experiment the
# paper names but never describes (ASSUMPTION A-19); one built from how
# strongly the sensors' readings move together on the training engines, with
# as many edges as the paper's graph (ASSUMPTION A-27); or one of two graphs
# drawn at random from the run's seed, which keep the paper's 41 edges but none
# of its engineering knowledge: "random" joins 41 pairs chosen at random, and
# "rewired" swaps the ends of the paper's own edges until which pairs are
# joined is random but every sensor keeps its number of connections
# (ASSUMPTION A-41: one graph per seed, redrawn until every sensor can reach
# every other). "zhou" and "ren" are two other studies' graphs drawn from engine
# physics, rebuilt on the run's sensors: the coupling rules of Zhou et al.
# (2027), and the pairs Ren et al. (2026) mark as physically coupled
# (ASSUMPTION A-45). "voltage" joins neighbouring voltage windows of a battery
# cell's charge curve (ASSUMPTION A-56), "plating" the three losses as the
# simulation's plating equations do (ASSUMPTION A-60).
SensorGraph = Literal["physics", "complete", "correlation", "random", "rewired", "zhou", "ren",
                      "voltage", "plating"]
SENSOR_GRAPHS: tuple[str, ...] = (
    "physics", "complete", "correlation", "random", "rewired", "zhou", "ren", "voltage", "plating")

# The two ways of rescaling that graph before the network uses it.
# ASSUMPTION A-21 covers the choice. Applied by normalize_adjacency() in
# graph/adjacency.py.
AdjacencyNormalization = Literal["symmetric", "row"]


@dataclass
class PreprocessingConfig:
    """Every setting used to turn the raw NASA files into arrays for the model.

    README.md in this folder explains each field below, one at a time.
    """

    subset: str = "FD001"

    # --- Cutting the histories into examples --------------------------------
    window_size: int = 30
    # ASSUMPTION A-05: move the window on by one cycle at a time. The paper
    # gives the window length in Table 6 but never says how far it moves.
    # Written up in docs/assumptions/A-05.md.
    window_stride: int = 1

    # --- Labels ------------------------------------------------------------
    # ASSUMPTION A-01: cap the label at 125 flight cycles. The paper's
    # Equation 19 says there is a cap but never prints the number; 125 was
    # measured off its Fig. 7. Written up in docs/assumptions/A-01.md.
    rul_max: int = 125
    # ASSUMPTION A-02: put the same ceiling on the test labels. The paper does
    # not say whether it does. The network's last layer cannot produce a number
    # above the ceiling, so leaving the test labels uncapped would charge it for
    # an error it is built to be unable to avoid. It can never raise the
    # reported RMSE or NASA score (R-squared and ASUE have no such guarantee),
    # so it must be stated whenever they are set beside published ones.
    # Corrected 2026-10-02: this said capping can only move our reported
    # numbers in our favour; found by the search for that claim after the
    # review of the playground's information cards on 2026-09-26. Written up
    # in docs/assumptions/A-02.md.
    clip_test_labels: bool = True

    # --- Which sensors -------------------------------------------------------
    # ASSUMPTION A-44: "paper" gives the network Table 3's 14 sensors, which
    # keep P15, a pressure that takes two values on FD001, and drop NRc, the
    # corrected core speed. "common" puts NRc in P15's place, the set most
    # C-MAPSS papers use, and joins it in the sensor graph to Nc and to every
    # sensor Nc is joined to, the rule Table 3 follows for the fan's corrected
    # speed. The paper's set is left out of the saved settings, so every run
    # stored before this setting existed keeps its digest. Written up in
    # docs/assumptions/A-44.md.
    sensor_set: SensorSet = "paper"
    # ASSUMPTION A-44: with the common set, "like_nc" joins NRc to Nc and to
    # Nc's eight neighbours; "like_nc_and_t24" joins it to T24 as well, the
    # temperature the data's NRc is Nc corrected by (finding F-25), a check
    # of how much the choice matters. The paper's set has no NRc and takes
    # only "like_nc". Left out of the saved settings when "like_nc".
    nrc_connections: NrcConnections = "like_nc"

    # --- Preparing the sensor readings --------------------------------------
    # ASSUMPTION A-03: put the sensors on a comparable scale with z-scores. The
    # paper never describes this step at all. Worth 3.83 cycles against the
    # alternative, which is the largest measured effect of any choice in this
    # project. Written up as A-03, A-22 and F-10, in docs/assumptions/A-03.md,
    # docs/assumptions/A-22.md and docs/findings/F-10.md.
    normalization: NormalizationMethod = "zscore"
    # ASSUMPTION A-04: smooth with a strength of 0.5. The paper's Section 3.2.3
    # attaches 0.5 to the wrong symbol, and this is the only reading that makes
    # the sentence mean anything. Written up in docs/assumptions/A-04.md.
    smoothing_alpha: float | None = 0.5

    # --- The sensor graph --------------------------------------------------
    # ASSUMPTION A-19: when repeating the paper's experiment "without physics
    # prior", stand in a graph where every sensor is joined to every other. The
    # paper names that experiment but never says what it used. Written up in
    # docs/assumptions/A-19.md. Leave this on "physics" for the paper's own graph.
    # ASSUMPTION A-27: "correlation" joins the 41 most strongly correlated
    # sensor pairs on the training engines, the same number of edges as the
    # paper's graph. The paper claims its graph captures more than correlations
    # but describes no correlation graph to compare against. Written up in
    # docs/assumptions/A-27.md.
    # ASSUMPTION A-41: "random" and "rewired" are drawn from `seed` below, so a
    # run whose seed varies gets a different graph on every seed. They are the
    # controls the audit of 2026-09-08 asked for in place of "complete", which
    # changes the number of edges as well as the knowledge. Written up in
    # docs/assumptions/A-41.md.
    graph: SensorGraph = "physics"
    # ASSUMPTION A-21: rescale the graph by rows. The paper never prints the
    # formula and two forms fit what it says. With nothing held back --
    # the default until 2026-09-08, and no longer what this file sets --
    # rows measured 0.25 cycles closer than the alternative over five seeds
    # under the learning-rate schedule in use now, one drop at the halfway
    # pass (paired p = 0.068, not significant), and 0.35 closer (p = 0.047)
    # under the schedule used until 2026-09-01, which shrank the rate after
    # every pass. That advantage does not survive holding engines out, so it
    # is a fact about this configuration only. Corrected 2026-10-02: this
    # comment gave 0.35 and p = 0.047 as the current figure, which belongs to
    # the superseded schedule; found by setting it beside A-21's table, which
    # holds both figures with their schedules. Also corrected 2026-10-02: it
    # said "until 2026-09-02", a day on which the held-back setting did not
    # change; the split came back on 2026-09-08, as the comment on
    # validation_fraction below says.
    # Written up in docs/assumptions/A-21.md, with the table of every
    # comparison.
    adjacency_normalization: AdjacencyNormalization = "row"

    # --- Holding engines back ------------------------------------------------
    # ASSUMPTION A-06: hold back 20 % of the training engines, chosen by engine
    # and never by window. The paper describes no held-out set and trains a
    # fixed 200 epochs, so this is an addition rather than a reading of it: a
    # run now restores the weights that scored best on the held-back engines
    # and may stop early. Reinstated as the default on 2026-09-08, reversing
    # the 2026-08-29 decision that removed it; the reversal and what it cost
    # are written up in docs/assumptions/A-06.md.
    validation_fraction: float = 0.2
    seed: int = 42

    # --- Bookkeeping -------------------------------------------------------
    notes: str = field(
        default=(
            "Settings for preparing the FD001 subset. The lines marked "
            "ASSUMPTION in config.py are choices we made because Wen et al. "
            "(2026) does not state them; see docs/assumptions/."
        )
    )

    def __post_init__(self) -> None:
        """Hold each number as its declared type, and reject any setting out of range or misspelled."""
        # Store each number as the type its field declares, so that 0 and 0.0,
        # which Python counts as equal, cannot give one setting two digests.
        for name in ("window_size", "window_stride", "rul_max", "seed"):
            value = getattr(self, name)
            if isinstance(value, numbers.Real) and float(value).is_integer():
                setattr(self, name, int(value))
        for name in ("validation_fraction", "smoothing_alpha"):
            value = getattr(self, name)
            if isinstance(value, numbers.Real):
                setattr(self, name, float(value))
        if isinstance(self.clip_test_labels, numbers.Real) and self.clip_test_labels in (0, 1):
            self.clip_test_labels = bool(self.clip_test_labels)
        # The sub-dataset names its dataset (data/datasets/), and the dataset
        # says which sensor sets, graphs and rescalings it can take (the last
        # check below).
        valid_subsets = [s for spec in DATASETS.values() for s in spec.subsets]
        if self.subset not in valid_subsets:
            raise ValueError(
                f"subset must be one of {valid_subsets}, got {self.subset!r}."
            )
        if self.window_size < 1:
            raise ValueError(f"window_size must be at least 1, got {self.window_size}.")
        if self.window_stride < 1:
            raise ValueError(
                f"window_stride must be at least 1, got {self.window_stride}."
            )
        if self.rul_max < 1:
            raise ValueError(f"rul_max must be positive, got {self.rul_max}.")
        if self.smoothing_alpha is not None and not 0.0 < self.smoothing_alpha <= 1.0:
            raise ValueError(
                "smoothing_alpha must lie in the interval (0, 1], or be None to "
                f"disable smoothing. Got {self.smoothing_alpha}."
            )
        if self.sensor_set not in SENSOR_SETS:
            raise ValueError(
                f"sensor_set must be one of {list(SENSOR_SETS)}, got {self.sensor_set!r}."
            )
        if self.nrc_connections not in NRC_CONNECTIONS:
            raise ValueError(
                f"nrc_connections must be one of {list(NRC_CONNECTIONS)}, "
                f"got {self.nrc_connections!r}."
            )
        if self.sensor_set == "paper" and self.nrc_connections != "like_nc":
            raise ValueError(
                "nrc_connections applies to the common sensor set only: the "
                "paper's set has no NRc."
            )
        if self.graph not in SENSOR_GRAPHS:
            raise ValueError(
                f"graph must be one of {list(SENSOR_GRAPHS)}, got {self.graph!r}."
            )
        if self.adjacency_normalization not in ("symmetric", "row"):
            raise ValueError(
                "adjacency_normalization must be 'symmetric' or 'row', got "
                f"{self.adjacency_normalization!r}."
            )
        if not 0.0 <= self.validation_fraction < 1.0:
            raise ValueError(
                "validation_fraction must be in [0, 1), got "
                f"{self.validation_fraction}."
            )
        # Checked last, so a name no dataset knows is reported as unknown first.
        spec = dataset_spec(self.dataset)
        for name, offered in (("sensor_set", spec.sensor_sets), ("graph", spec.graphs_for(self.sensor_set)),
                              ("normalization", spec.normalizations)):
            if getattr(self, name) not in offered:
                raise ValueError(
                    f"{spec.label} ({self.subset}) takes {name} {list(offered)}, "
                    f"got {getattr(self, name)!r}. data/datasets/README.md says why."
                )

    @property
    def dataset(self) -> str:
        """Which dataset the sub-dataset belongs to, "cmapss", "ncmapss" or "battery"; never saved, since the subset names it."""
        return dataset_of_subset(self.subset)

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration as a plain dictionary, ready to be saved; the paper's sensor set is not written."""
        values = dataclasses.asdict(self)
        # ASSUMPTION A-44: the paper's sensor set, the only one there was until
        # 2026-11-30, is left unwritten, so every settings file and digest made
        # before then still describes its run exactly; so is NRc's first way
        # of being joined, so the first runs on the common set keep theirs.
        if values["sensor_set"] == "paper":
            del values["sensor_set"]
        if values["nrc_connections"] == "like_nc":
            del values["nrc_connections"]
        return values

    def digest(self) -> str:
        """Six hexadecimal characters that change with any setting and never with the notes."""
        text = json.dumps(settings_without_notes(self.to_dict()), sort_keys=True, default=str)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:6]

    def save(self, path: str | Path) -> Path:
        """Write the configuration to a YAML file and return the path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        return path


def settings_without_notes(values: Mapping[str, Any]) -> dict[str, Any]:
    """Saved preprocessing settings with the prose notes left out, since they change no number."""
    return {key: value for key, value in values.items() if key != "notes"}


def load_config(path: str | Path) -> PreprocessingConfig:
    """Read settings back from a YAML file. An unknown key is an error."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    known = {f.name for f in dataclasses.fields(PreprocessingConfig)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(
            f"Unknown configuration key(s) in {path}: {sorted(unknown)}. "
            f"Valid keys are: {sorted(known)}."
        )
    return PreprocessingConfig(**raw)
