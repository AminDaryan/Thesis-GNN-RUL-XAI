"""Turns each sensor's window of cycles into the numbers its graph node carries.

Read README.md in this folder. It explains what a temporal stage is, why the
reduction happens here rather than in the preprocessing, and what each option
does.
"""

from __future__ import annotations

from typing import Literal, get_args

import torch
from torch import Tensor, nn

from ...utils.logging_setup import get_logger

__all__ = [
    "LSTMStage",
    "LastCycle",
    "MeanWindow",
    "RawWindow",
    "TCNStage",
    "TemporalStage",
    "TemporalStageName",
    "WindowSummary",
    "build_temporal_stage",
    "tcn_receptive_field",
]

logger = get_logger(__name__)

# Every stage the configuration may name. README.md describes each one.
TemporalStageName = Literal[
    "last_cycle", "mean_window", "window_summary", "raw_window", "lstm", "gru", "tcn"
]


class TemporalStage(nn.Module):
    """One sensor's window of cycles in, the numbers its node carries out."""

    # Left without defaults on purpose: a stage that forgets to set one fails
    # the first time it is used, rather than inheriting a value that happens to
    # be right here and wrong for the next stage.
    window_size: int
    out_features: int

    def forward(self, windows: Tensor) -> Tensor:
        """(batch, nodes, window_size) -> (batch, nodes, out_features)."""
        raise NotImplementedError

    def _check(self, windows: Tensor) -> None:
        """Refuse a batch that is not the window this stage was built for."""
        if windows.dim() != 3:
            raise ValueError(
                "windows must be shaped (batch, nodes, window_size), got "
                f"{tuple(windows.shape)}."
            )
        if windows.shape[2] != self.window_size:
            raise ValueError(
                f"{type(self).__name__} was built for a window of "
                f"{self.window_size} cycle(s), got {windows.shape[2]}."
            )


class LastCycle(TemporalStage):
    """Keep the most recent cycle of each window and drop the rest."""

    def __init__(self, window_size: int) -> None:
        super().__init__()
        if window_size < 1:
            raise ValueError(f"window_size must be at least 1, got {window_size}.")
        self.window_size = int(window_size)
        self.out_features = 1

    # ASSUMPTION A-07: give each sensor node one number, the last cycle of its
    # window. Table 4 prints one number per sensor entering the first graph
    # layer; in the paper that number leaves a per-sensor recurrent stage this
    # project can also build now (see LSTMStage), and this stage is the
    # stand-in used when it is not built. The choice is made here, in the
    # model, rather than in data/windowing/ where it used to be made and
    # looked like a property of the data. Written up in docs/assumptions/A-07.md.
    def forward(self, windows: Tensor) -> Tensor:
        self._check(windows)
        return windows[:, :, -1:]


class MeanWindow(TemporalStage):
    """Average each sensor's window into one number."""

    def __init__(self, window_size: int) -> None:
        super().__init__()
        if window_size < 1:
            raise ValueError(f"window_size must be at least 1, got {window_size}.")
        self.window_size = int(window_size)
        self.out_features = 1

    # ASSUMPTION A-07: the other reduction that keeps Table 4's printed shape,
    # each sensor's average over its 30 readings. Measured against the last
    # cycle in the sensitivity study of 2026-09-29 (finding F-19): 5.744 cycles
    # worse on the test engines over five seeds, indistinguishable on the
    # held-back ones.
    def forward(self, windows: Tensor) -> Tensor:
        self._check(windows)
        return windows.mean(dim=2, keepdim=True)


class WindowSummary(TemporalStage):
    """Give each sensor three numbers: its last reading, its average, and its change."""

    def __init__(self, window_size: int) -> None:
        super().__init__()
        if window_size < 2:
            raise ValueError(
                f"window_size must be at least 2 to have a change, got {window_size}."
            )
        self.window_size = int(window_size)
        self.out_features = 3

    # ASSUMPTION A-28: not in the paper. Each sensor node carries its last
    # reading, the average of its window, and how far the best straight line
    # through the window rises from the first cycle to the last, in the same
    # units as the readings rather than per cycle, so all three start on one
    # scale. The paper's nodes carry one number, from a per-sensor LSTM; this
    # is a hand-made stand-in used to measure what the trend is worth.
    def forward(self, windows: Tensor) -> Tensor:
        self._check(windows)
        steps = torch.arange(self.window_size, dtype=windows.dtype, device=windows.device)
        steps = steps - steps.mean()
        slope = (windows * steps).sum(dim=2) / (steps * steps).sum()
        change = slope * (self.window_size - 1)
        return torch.stack([windows[:, :, -1], windows.mean(dim=2), change], dim=2)


class RawWindow(TemporalStage):
    """Hand the graph layer every cycle. This is NOT a temporal encoder.

    README.md in this folder explains why this is kept, gated, and named.
    """

    def __init__(self, window_size: int) -> None:
        super().__init__()
        if window_size < 1:
            raise ValueError(f"window_size must be at least 1, got {window_size}.")
        self.window_size = int(window_size)
        self.out_features = int(window_size)

    def forward(self, windows: Tensor) -> Tensor:
        self._check(windows)
        return windows


class LSTMStage(TemporalStage):
    """One recurrent network per sensor, as the paper's Section 2.2 describes."""

    def __init__(
        self,
        *,
        window_size: int,
        n_nodes: int,
        hidden_size: int = 32,
        num_layers: int = 1,
        out_features: int = 1,
        shared_across_sensors: bool = False,
        cell: Literal["lstm", "gru"] = "lstm",
    ) -> None:
        super().__init__()
        if window_size < 1:
            raise ValueError(f"window_size must be at least 1, got {window_size}.")
        if n_nodes < 1:
            raise ValueError(f"n_nodes must be at least 1, got {n_nodes}.")
        if hidden_size < 1:
            raise ValueError(f"hidden_size must be at least 1, got {hidden_size}.")
        if out_features < 1:
            raise ValueError(f"out_features must be at least 1, got {out_features}.")

        self.window_size = int(window_size)
        self.out_features = int(out_features)
        self.n_nodes = int(n_nodes)
        self.hidden_size = int(hidden_size)
        self.shared_across_sensors = bool(shared_across_sensors)
        self.cell_kind = cell

        # The paper's Section 2.2 gives every sensor its own network: "Each
        # sensor s in {1, 2, ..., n} is associated with a dedicated LSTM
        # network", and Equation 7 indexes the hidden state by sensor. That is
        # what the paper describes, so it is a citation and not a choice.
        # shared_across_sensors=True is a cheaper departure from it, and a
        # number produced with it must say so.
        # ASSUMPTION A-34: set no starting values here, so PyTorch's own apply:
        # every multiplier and offset of the cells and of the projection below
        # is drawn evenly from -1/sqrt(hidden_size) to +1/sqrt(hidden_size), and
        # each forget gate starts near one half; Gers et al. (2000) start theirs
        # above one half (0.62 and 0.73 for their first two blocks). The paper
        # gives no starting values. Written up in docs/assumptions/A-34.md.
        # ASSUMPTION A-36: cell="gru" puts a gated recurrent unit where each
        # LSTM goes. The paper has no such stage; it borrows the LSTM stage's
        # width, single layer and projection (A-26), and PyTorch's GRU applies
        # its reset gate after the memory's multipliers, where Cho et al. (2014)
        # print it before them.
        maker = nn.LSTM if cell == "lstm" else nn.GRU
        count = 1 if self.shared_across_sensors else self.n_nodes
        self.cells = nn.ModuleList(
            maker(
                input_size=1,
                hidden_size=self.hidden_size,
                num_layers=int(num_layers),
                batch_first=True,
            )
            for _ in range(count)
        )
        # ASSUMPTION A-26: take the hidden state of the last cycle and put one
        # linear layer on it to reach the width Table 4 prints. The paper gives
        # no hidden size, no depth and no projection: Table 4 has no recurrent
        # row at all, and Table 6 lists only the learning rate, epochs, batch
        # size, time steps, optimiser and loss. Written up in
        # docs/assumptions/A-26.md.
        self.project = nn.Linear(self.hidden_size, self.out_features)

        logger.info(
            "Built %s temporal stage: %d cell(s) of hidden size %d over a "
            "%d-cycle window, projected to %d number(s) per sensor. %d "
            "parameters.",
            cell.upper(),
            count,
            self.hidden_size,
            self.window_size,
            self.out_features,
            sum(p.numel() for p in self.parameters()),
        )

    def forward(self, windows: Tensor) -> Tensor:
        self._check(windows)
        if windows.shape[1] != self.n_nodes:
            raise ValueError(
                f"this stage was built for {self.n_nodes} sensor(s), got "
                f"{windows.shape[1]}."
            )
        if self.shared_across_sensors:
            batch, nodes, width = windows.shape
            flat = windows.reshape(batch * nodes, width, 1)
            last = self.cells[0](flat)[0][:, -1, :]
            return self.project(last).reshape(batch, nodes, self.out_features)

        ends = [
            self.cells[node](windows[:, node, :, None])[0][:, -1, :]
            for node in range(self.n_nodes)
        ]
        return self.project(torch.stack(ends, dim=1))


def tcn_receptive_field(kernel_size: int, levels: int) -> int:
    """How many of the latest cycles the TCN stage's last output can see."""
    # Two convolutions per block, block i spaced 2**i cycles apart, each adding
    # (kernel_size - 1) * 2**i cycles: 1 + 2 * (kernel_size - 1) * (2**levels - 1).
    return 1 + 2 * (int(kernel_size) - 1) * (2 ** int(levels) - 1)


class _CausalConv(nn.Module):
    """A dilated convolution along the cycles that never reads a later cycle."""

    def __init__(self, channels_in: int, channels_out: int, *, kernel_size: int,
                 dilation: int, groups: int) -> None:
        super().__init__()
        self.left = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(channels_in, channels_out, kernel_size,
                              dilation=dilation, groups=groups)

    def forward(self, x: Tensor) -> Tensor:
        # ASSUMPTION A-43: pad only on the earlier side, with zeros, so output
        # cycle t is built from cycles t, t-d, t-2d, ... and never from t+1.
        return self.conv(nn.functional.pad(x, (self.left, 0)))


class _TCNBlock(nn.Module):
    """Two causal convolutions and a shortcut, after Bai et al. (2018, Fig. 1b) without their weight norm and dropout."""

    def __init__(self, channels_in: int, channels_out: int, *, kernel_size: int,
                 dilation: int, groups: int) -> None:
        super().__init__()
        self.first = _CausalConv(channels_in, channels_out, kernel_size=kernel_size,
                                 dilation=dilation, groups=groups)
        self.second = _CausalConv(channels_out, channels_out, kernel_size=kernel_size,
                                  dilation=dilation, groups=groups)
        self.shortcut = (
            nn.Conv1d(channels_in, channels_out, 1, groups=groups)
            if channels_in != channels_out else nn.Identity()
        )

    def forward(self, x: Tensor) -> Tensor:
        inner = torch.relu(self.second(torch.relu(self.first(x))))
        return torch.relu(inner + self.shortcut(x))


class TCNStage(TemporalStage):
    """One temporal convolutional network per sensor: causal, dilated, with shortcuts."""

    def __init__(
        self,
        *,
        window_size: int,
        n_nodes: int,
        channels: int = 32,
        kernel_size: int = 2,
        levels: int = 4,
        out_features: int = 1,
        shared_across_sensors: bool = False,
    ) -> None:
        super().__init__()
        for name, value, low in (("window_size", window_size, 1), ("n_nodes", n_nodes, 1),
                                 ("channels", channels, 1), ("kernel_size", kernel_size, 2),
                                 ("levels", levels, 1), ("out_features", out_features, 1)):
            if int(value) < low:
                raise ValueError(f"{name} must be at least {low}, got {value}.")
        self.window_size = int(window_size)
        self.out_features = int(out_features)
        self.n_nodes = int(n_nodes)
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.levels = int(levels)
        self.shared_across_sensors = bool(shared_across_sensors)
        self.receptive_field = tcn_receptive_field(self.kernel_size, self.levels)
        # Read by the network's layer summary, which names a learning stage.
        self.cell_kind = "tcn"

        # ASSUMPTION A-43: a stage the paper does not have. Each sensor gets its
        # own network, as Section 2.2 gives each sensor its own LSTM: the
        # fourteen run side by side as one grouped convolution, group s seeing
        # only sensor s. Each of `levels` blocks holds two causal convolutions
        # of width `channels` and kernel `kernel_size`, spaced 1, 2, 4, ...
        # cycles apart, with ReLU and a shortcut (Bai et al. 2018, Fig. 1b),
        # but without their weight normalisation and dropout, which no other
        # stage here has (A-40). Defaults: kernel 2, four blocks, so the last
        # output sees 31 positions, the 30-cycle window and one padded zero;
        # width 32, the recurrent stages' default hidden size, because the
        # model's settings give both stages the one number, temporal_hidden.
        groups = 1 if self.shared_across_sensors else self.n_nodes
        blocks = []
        width_in = 1
        for level in range(self.levels):
            blocks.append(_TCNBlock(width_in * groups, self.channels * groups,
                                    kernel_size=self.kernel_size, dilation=2 ** level,
                                    groups=groups))
            width_in = self.channels
        self.blocks = nn.Sequential(*blocks)
        # ASSUMPTION A-43: as the LSTM stage does (A-26), keep the last cycle's
        # output and put one linear layer, shared by the sensors, on it.
        self.project = nn.Linear(self.channels, self.out_features)
        if self.receptive_field < self.window_size:
            logger.warning(
                "TCN stage sees only the last %d of the %d cycles in a window.",
                self.receptive_field, self.window_size,
            )
        logger.info(
            "Built TCN temporal stage: %d network(s), %d block(s) of width %d, "
            "kernel %d, the last output reaching back %d position(s) over a "
            "%d-cycle window, projected to %d number(s) per sensor. %d parameters.",
            groups, self.levels, self.channels, self.kernel_size,
            self.receptive_field, self.window_size, self.out_features,
            sum(p.numel() for p in self.parameters()),
        )

    def forward(self, windows: Tensor) -> Tensor:
        self._check(windows)
        if windows.shape[1] != self.n_nodes:
            raise ValueError(
                f"this stage was built for {self.n_nodes} sensor(s), got "
                f"{windows.shape[1]}."
            )
        batch, nodes, width = windows.shape
        if self.shared_across_sensors:
            last = self.blocks(windows.reshape(batch * nodes, 1, width))[:, :, -1]
        else:
            last = self.blocks(windows)[:, :, -1]
        return self.project(last.reshape(batch, nodes, self.channels))


def build_temporal_stage(
    name: str,
    *,
    window_size: int,
    n_nodes: int,
    hidden_size: int = 32,
    out_features: int = 1,
    shared_across_sensors: bool = False,
    kernel_size: int = 2,
    levels: int = 4,
) -> TemporalStage:
    """Build the stage named. Every option returns the same kind of object."""
    if name == "last_cycle":
        return LastCycle(window_size)
    if name == "mean_window":
        return MeanWindow(window_size)
    if name == "window_summary":
        return WindowSummary(window_size)
    if name == "raw_window":
        return RawWindow(window_size)
    if name in ("lstm", "gru"):
        return LSTMStage(
            window_size=window_size,
            n_nodes=n_nodes,
            hidden_size=hidden_size,
            out_features=out_features,
            shared_across_sensors=shared_across_sensors,
            cell=name,  # type: ignore[arg-type]
        )
    if name == "tcn":
        return TCNStage(
            window_size=window_size,
            n_nodes=n_nodes,
            channels=hidden_size,
            kernel_size=kernel_size,
            levels=levels,
            out_features=out_features,
            shared_across_sensors=shared_across_sensors,
        )
    raise ValueError(
        f"temporal stage must be one of {list(get_args(TemporalStageName))}, "
        f"got {name!r}."
    )
