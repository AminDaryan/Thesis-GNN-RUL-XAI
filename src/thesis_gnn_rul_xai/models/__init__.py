"""The network itself.

Needs PyTorch: pip install -e ".[model]"

Read README.md in this folder. It explains everything these files do.
"""

from .config import SPATIAL_STAGES, ModelConfig, build_model, load_model_config
from .estgnn import ESTGNN
from .layers import GraphConvolution, RelationalGraphConvolution
from .temporal import (
    LastCycle,
    LSTMStage,
    MeanWindow,
    RawWindow,
    TCNStage,
    TemporalStage,
    WindowSummary,
    build_temporal_stage,
    tcn_receptive_field,
)

__all__ = [
    "ESTGNN",
    "SPATIAL_STAGES",
    "GraphConvolution",
    "LSTMStage",
    "LastCycle",
    "MeanWindow",
    "ModelConfig",
    "RawWindow",
    "RelationalGraphConvolution",
    "TCNStage",
    "TemporalStage",
    "WindowSummary",
    "build_model",
    "build_temporal_stage",
    "load_model_config",
    "tcn_receptive_field",
]
