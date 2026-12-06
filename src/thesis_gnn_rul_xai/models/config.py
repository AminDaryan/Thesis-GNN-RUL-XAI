"""Every setting that decides the shape of the network, in one object a run can record.

Read README.md in this folder. It explains what every setting below means and
which of them the paper states.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, get_args

import numpy as np
import yaml

from ..graph.relations import relation_table
from .estgnn import ESTGNN, FC_HIDDEN_SIZE, GCN_HIDDEN_SIZES, SPATIAL_STAGES
from .temporal import TemporalStageName, build_temporal_stage

__all__ = ["SPATIAL_STAGES", "ModelConfig", "build_model", "load_model_config"]


@dataclass
class ModelConfig:
    """The temporal stage and the graph layers, with Table 4's widths as defaults."""

    temporal: str = "last_cycle"
    # ASSUMPTION A-26: one recurrent layer of hidden size 32, projected to one
    # number per sensor. Section 2.2 gives the count of networks, never their size.
    # ASSUMPTION A-43: the TCN reads this same setting as its width, so its
    # default is 32 too, the size partner of the LSTM at 64, not of this default.
    temporal_hidden: int = 32
    temporal_out_features: int = 1
    # Section 2.2 gives every sensor its own network, so sharing one is not the paper.
    shared_across_sensors: bool = False
    gcn_hidden: tuple[int, ...] = GCN_HIDDEN_SIZES
    fc_hidden: int = FC_HIDDEN_SIZE
    # ASSUMPTION A-12: the graph layers carry no bias. Table 4 lists only W.
    gcn_bias: bool = False
    # ASSUMPTION A-42: "none" removes the graph layers and nothing replaces them;
    # the temporal stage's (B, 14, F) is flattened straight into FC-1. Section 4.3
    # names "ESTGNN w/o GCN" and never says what its layers were.
    # ASSUMPTION A-46: "rgcn" keeps the three graph layers and gives each kind of
    # connection, labelled in graph/relations.py, a weight matrix of its own.
    # The paper has no such network; its connections carry no labels.
    spatial: str = "gcn"
    # ASSUMPTION A-43: the TCN stage's kernel and number of blocks; kernel 2 and
    # four blocks let its last output see 31 cycles, just covering the window.
    # Used only with temporal="tcn", and left out of the record otherwise.
    temporal_kernel: int = 2
    temporal_levels: int = 4

    def __post_init__(self) -> None:
        """Check every value, so a bad setting fails before any training starts."""
        stages = get_args(TemporalStageName)
        if self.temporal not in stages:
            raise ValueError(
                f"temporal must be one of {list(stages)}, got {self.temporal!r}."
            )
        if self.spatial not in SPATIAL_STAGES:
            raise ValueError(
                f"spatial must be one of {list(SPATIAL_STAGES)}, got {self.spatial!r}."
            )
        self.gcn_hidden = tuple(int(width) for width in self.gcn_hidden)
        if not self.gcn_hidden or min(self.gcn_hidden) < 1:
            raise ValueError(
                f"gcn_hidden needs at least one positive width, got {self.gcn_hidden}."
            )
        for name in ("temporal_hidden", "temporal_out_features", "fc_hidden",
                     "temporal_levels"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be at least 1, got {getattr(self, name)}.")
        if int(self.temporal_kernel) < 2:
            raise ValueError(
                f"temporal_kernel must be at least 2, got {self.temporal_kernel}."
            )
        # Any other stage would ignore the TCN's two settings and to_dict() leaves
        # them out of its record, so a run would not show what was asked for.
        if self.temporal != "tcn" and (self.temporal_kernel, self.temporal_levels) != (2, 4):
            raise ValueError(
                "temporal_kernel and temporal_levels describe the TCN stage; with "
                f"temporal={self.temporal!r} leave both at their defaults."
            )
        # Two settings that would change the name and the digest of a network
        # they cannot change are refused, so one network never gets two names.
        if self.spatial == "none" and (self.gcn_hidden != GCN_HIDDEN_SIZES or self.gcn_bias):
            raise ValueError(
                "gcn_hidden and gcn_bias describe the graph layers, and with "
                "spatial='none' there are none; leave both at their defaults."
            )

    @property
    def recurrent(self) -> bool:
        """Whether the temporal stage carries a memory from cycle to cycle: lstm or gru."""
        return self.temporal in ("lstm", "gru")

    @property
    def has_graph_layers(self) -> bool:
        """Whether the network these settings describe has graph layers at all."""
        return self.spatial != "none"

    def to_dict(self) -> dict[str, Any]:
        """Return the settings as a plain dictionary, ready to be saved; spatial is left out at its default."""
        settings = dataclasses.asdict(self)
        settings["gcn_hidden"] = list(self.gcn_hidden)
        # Left out at "gcn" so every record, digest and run name made before the
        # setting existed stays what it was; README.md says why.
        if self.spatial == "gcn":
            del settings["spatial"]
        # The same for the TCN's two settings, which no other stage has.
        if self.temporal != "tcn":
            del settings["temporal_kernel"]
            del settings["temporal_levels"]
        return settings

    def digest(self) -> str:
        """Six hexadecimal characters that change whenever any setting does."""
        text = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:6]

    def save(self, path: str | Path) -> Path:
        """Write the settings to a YAML file and return the path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")
        return path


def load_model_config(path: str | Path) -> ModelConfig:
    """Read settings back from a YAML file. An unknown key is an error."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    known = {f.name for f in dataclasses.fields(ModelConfig)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(
            f"Unknown model setting(s) in {path}: {sorted(unknown)}. "
            f"Valid keys are: {sorted(known)}."
        )
    return ModelConfig(**raw)


def build_model(
    adjacency: np.ndarray,
    config: ModelConfig,
    *,
    window_size: int,
    rul_max: int,
    sensor_symbols: Sequence[str] | None = None,
    graph: str = "physics",
) -> ESTGNN:
    """Build the network these settings describe, on the graph given; sensor_symbols names its rows and graph its kind, both needed only for labelled connections."""
    relations = None
    if config.spatial == "rgcn":
        if sensor_symbols is None:
            raise ValueError(
                "spatial='rgcn' looks up each connection's label by sensor name, so "
                "build_model needs sensor_symbols, the name of each row of the graph."
            )
        # ASSUMPTION A-46: on the paper's physics graph, each connection's label
        # is the construction step of Wen et al. (2026, Section 2.3.1) that
        # joins the pair. ASSUMPTION A-51: on the zhou graph, it is the process
        # of Zhou et al. (2027, Table 2) whose rule joins it. Both in graph/relations.py.
        relations = relation_table(sensor_symbols, graph)
    return ESTGNN(
        adjacency,
        temporal=build_temporal_stage(
            config.temporal,
            window_size=window_size,
            n_nodes=int(np.asarray(adjacency).shape[0]),
            hidden_size=config.temporal_hidden,
            out_features=config.temporal_out_features,
            shared_across_sensors=config.shared_across_sensors,
            kernel_size=config.temporal_kernel,
            levels=config.temporal_levels,
        ),
        rul_max=rul_max,
        gcn_hidden=config.gcn_hidden,
        fc_hidden=config.fc_hidden,
        gcn_bias=config.gcn_bias,
        spatial=config.spatial,
        # Asked for by name, so these are the stages the guard lets through.
        # ASSUMPTION A-28: the window summary hands the first graph layer three
        # numbers made from the cycles, so its weights mix time; named, not hidden.
        allow_time_in_the_graph_layer=config.temporal in ("raw_window", "window_summary"),
        relations=relations,
    )
