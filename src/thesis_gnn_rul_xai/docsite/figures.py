"""Draws the website's diagrams, every one of them from this repository's data.

Read README.md in this folder. It explains everything this file does, which
figures need the NASA files and what each one is teaching.
"""

from __future__ import annotations

import html
import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from ..data.labeling import piecewise_rul_curve
from ..data.sensors import (
    NCMAPSS_FLIGHT_CONDITIONS,
    NCMAPSS_MEASUREMENTS,
    PAPER_SENSOR_SYMBOLS,
    SENSORS,
    symbol_to_column,
)
from ..graph.adjacency import (
    adjacency_report,
    build_physics_adjacency,
    normalize_adjacency,
    pairs_beyond_reach,
    to_networkx,
)
from ..utils.paths import raw_data_dir
from .worked_example import draw as draw_worked_example

__all__ = [
    "FIGURES",
    "DataMissing",
    "Figure",
    "figure_names",
    "render_figure",
]


class DataMissing(Exception):
    """Raised when a figure needs the NASA files and they are not present."""


@dataclass(frozen=True)
class Figure:
    """One diagram: the name a page asks for it by, how to draw it, and what it needs first."""

    name: str
    draw: Callable[[], str]
    needs_data: bool = False
    needs_torch: bool = False


# The drawing area every figure is laid out in, before the browser scales it.
# _graph_layout scales the sensor positions to it, so the playground, which
# draws its own sensor graph from those positions, imports these two as well.
_WIDTH = 860.0
_HEIGHT = 520.0

# The colour of each part of the engine, used only by the engine drawing.
# Stations in one group share a colour: HPT cooling and LPT cooling are both
# "turbine cooling". draw_engine reads which sensors sit at a station from the
# station field of the sensor table in data/sensors/. It chooses by hand only
# where each station is drawn, and types the footnote naming the kept sensors
# it leaves out, which a test in tests/test_docsite.py holds to the table.
# Corrected 2026-10-02, when this file was checked against its own code: the
# comment said the sensor graph used these colours too, untrue from the day it
# was written (2026-09-18, in the change that removed that graph), and that no
# station was typed here, while draw_engine typed all seven with their sensors.
_GROUP_HUE: dict[str, str] = {
    "fan and bypass": "var(--fig-fan, #2f7fd1)",
    "LPC outlet": "var(--fig-lpc, #6b4fbb)",
    "HPC outlet": "var(--fig-hpc, #c2521f)",
    "combustor": "var(--fig-burn, #b3261e)",
    "core shaft": "var(--fig-core, #8a6d00)",
    "LPT outlet": "var(--fig-lpt, #1c7a5e)",
    "turbine cooling": "var(--fig-cool, #0f6b86)",
    "bleed": "var(--fig-bleed, #6a6a6a)",
}
_STATION_GROUP: dict[str, str] = {
    "Fan inlet": "fan and bypass",
    "Bypass duct": "fan and bypass",
    "Fan shaft": "fan and bypass",
    "LPC outlet": "LPC outlet",
    "HPC outlet": "HPC outlet",
    "Combustor": "combustor",
    "Core shaft": "core shaft",
    "LPT outlet": "LPT outlet",
    "HPT cooling": "turbine cooling",
    "LPT cooling": "turbine cooling",
    "Bleed system": "bleed",
}
_STATION_HUE = {station: _GROUP_HUE[group] for station, group in _STATION_GROUP.items()}


_WORDS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")


def _word(count: int) -> str:
    """A small count in words, as a sentence says it, and in digits from eleven up."""
    return _WORDS[count] if 0 <= count < len(_WORDS) else str(count)


def _open(width: float = _WIDTH, height: float = _HEIGHT, extra: str = "") -> str:
    """The opening tag every figure shares, sized so the browser can scale it."""
    return (
        f'<svg class="figure-svg" viewBox="0 0 {width:g} {height:g}" '
        f'preserveAspectRatio="xMidYMid meet" role="img" '
        f'xmlns="http://www.w3.org/2000/svg">{extra}'
    )


def _text(
    x: float,
    y: float,
    body: str,
    *,
    size: float = 13,
    anchor: str = "middle",
    weight: str = "400",
    fill: str = "var(--fig-ink, #1a1a1a)",
    opacity: float = 1.0,
    family: str = "inherit",
    halo: bool = False,
) -> str:
    """One piece of text, escaped, with the settings the figures keep reusing."""
    style = f"font-family:{family};" if family != "inherit" else ""
    # A halo is an outline in the background colour drawn under the letters,
    # so a label stays readable over a fill whose shade changes as it animates.
    outline = (
        ' stroke="var(--fig-bg, #ffffff)" stroke-width="3" stroke-linejoin="round" '
        'paint-order="stroke"'
        if halo
        else ""
    )
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
        f'font-size="{size:g}" font-weight="{weight}" fill="{fill}" '
        f'opacity="{opacity:g}" style="{style}"{outline}>{html.escape(body)}</text>'
    )


def _mono(x: float, y: float, body: str, **kwargs: object) -> str:
    """A piece of text in the fixed-width face, for shapes and numbers."""
    # The website's stylesheet sets --mono; a notebook displaying the same
    # figure does not, so the list after the comma is what it falls back to.
    kwargs.setdefault("family", "var(--mono, Consolas, Menlo, monospace)")
    return _text(x, y, body, **kwargs)  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# The sensor graph
# --------------------------------------------------------------------------


def _graph_layout() -> tuple[nx.Graph, dict[str, tuple[float, float]], dict[str, int]]:
    """Place the 14 real sensors on the canvas, and count how many neighbours each has."""
    matrix, symbols = build_physics_adjacency()
    graph = to_networkx(matrix, symbols)
    raw = nx.kamada_kawai_layout(graph)

    xs = [float(p[0]) for p in raw.values()]
    ys = [float(p[1]) for p in raw.values()]
    span_x = max(xs) - min(xs) or 1.0
    span_y = max(ys) - min(ys) or 1.0
    margin_x, margin_y = 96.0, 84.0

    placed = {
        node: (
            margin_x + (float(p[0]) - min(xs)) / span_x * (_WIDTH - 2 * margin_x),
            margin_y + (float(p[1]) - min(ys)) / span_y * (_HEIGHT - 2 * margin_y - 40),
        )
        for node, p in raw.items()
    }
    degrees = {node: int(degree) for node, degree in graph.degree()}
    return graph, placed, degrees


def _node_radius(degree: int) -> float:
    """Node size, growing with how many neighbours a sensor has."""
    return 15.0 + 1.9 * degree


def _cut_sensors(graph: nx.Graph) -> tuple[set[str], str]:
    """The sensors whose removal splits the graph, and the words that key their ring."""
    cut = sorted(nx.articulation_points(graph))
    if not cut:
        return set(), ""
    if len(cut) > 1:
        return set(cut), "dashed ring: remove any one of these sensors and the graph splits"
    rest = graph.subgraph(set(graph.nodes()) - set(cut))
    parts = nx.number_connected_components(rest)
    return set(cut), (
        f"dashed ring: remove this sensor and the graph splits into {_word(parts)} parts"
    )


def _ring(x: float, y: float, radius: float) -> str:
    """The dashed ring drawn round a sensor whose removal splits the graph."""
    return (
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius + 5:.1f}" fill="none" '
        f'stroke="var(--fig-ink, #1a1a1a)" stroke-opacity="0.75" stroke-width="2" '
        f'stroke-dasharray="4 3" />'
    )


def draw_message_passing() -> str:
    """Information leaving P15 through three graph layers, animated over the real sensor graph."""
    graph, pos, degrees = _graph_layout()
    source, layers = "P15", 3
    distance = nx.single_source_shortest_path_length(graph, source)
    cut, cut_key = _cut_sensors(graph)

    # One second per layer, then a pause, then the whole thing again.
    step, pause = 1.6, 2.2
    cycle = step * (layers + 1) + pause

    edges = []
    for a, b in graph.edges():
        near = min(distance.get(a, 99), distance.get(b, 99))
        far = max(distance.get(a, 99), distance.get(b, 99))
        carries = far <= layers and far == near + 1
        begin = step * far
        pulse = (
            f'<animate attributeName="stroke-opacity" values="0.25;1;0.25" '
            f'keyTimes="0;0.5;1" dur="{step:g}s" begin="{begin:g}s" '
            f'repeatCount="indefinite" '
            f'repeatDur="{cycle:g}s" fill="freeze" />'
            if carries
            else ""
        )
        edges.append(
            f'<line x1="{pos[a][0]:.1f}" y1="{pos[a][1]:.1f}" '
            f'x2="{pos[b][0]:.1f}" y2="{pos[b][1]:.1f}" '
            f'stroke="var(--fig-edge, #b9c0cb)" stroke-width="{2.4 if carries else 1.3:g}" '
            f'stroke-opacity="0.3">{pulse}</line>'
        )

    nodes = []
    for node, (x, y) in pos.items():
        radius = _node_radius(degrees[node])
        hops = distance.get(node, 99)
        reached = hops <= layers
        colour = (
            "var(--fig-accent, #2f7fd1)" if reached else "var(--fig-muted, #9aa3b0)"
        )
        fill_animation = (
            f'<animate attributeName="fill-opacity" '
            f'values="0.12;0.12;0.95;0.95" '
            f'keyTimes="0;{max(hops, 0.001) * step / cycle:.4f};'
            f'{min((hops * step + 0.45) / cycle, 0.999):.4f};1" '
            f'dur="{cycle:g}s" repeatCount="indefinite" />'
            if reached
            else ""
        )
        badge = (
            _mono(x, y + radius + 15, f"{hops} hop" + ("s" if hops != 1 else ""),
                  size=10, opacity=0.6)
            if reached
            else _mono(x, y + radius + 15, f"{hops} hops — never", size=10,
                       fill="var(--fig-warn, #c2521f)", opacity=0.85)
        )
        nodes.append(
            f"<g>{_ring(x, y, radius) if node in cut else ''}"
            f"<circle cx='{x:.1f}' cy='{y:.1f}' r='{radius:.1f}' fill='{colour}' "
            f"fill-opacity='{0.95 if hops == 0 else 0.12:g}' "
            f"stroke='{colour}' stroke-width='2'>{fill_animation}</circle>"
            + _mono(x, y + 4, node, size=12, weight="600",
                    fill="var(--fig-ink, #1a1a1a)", halo=True)
            + badge
            + "</g>"
        )

    counts = ", ".join(_word(n) for n in range(1, layers))
    caption = _text(
        _WIDTH / 2,
        _HEIGHT - 22,
        f"Information leaving {source} after {counts} and {_word(layers)} graph layers",
        size=13,
        opacity=0.72,
    ) + (
        _text(_WIDTH / 2, _HEIGHT - 4, cut_key, size=11.5, opacity=0.6) if cut_key else ""
    )
    return _open() + "".join(edges) + "".join(nodes) + caption + "</svg>"


def draw_adjacency_matrix() -> str:
    """The 14 by 14 table itself, before and after the row normalisation."""
    matrix, symbols = build_physics_adjacency()
    normalized = normalize_adjacency(matrix, method="row")

    cell, left, top = 21.0, 74.0, 112.0
    panels = []
    for index, (data, title) in enumerate(
        ((matrix, "A — the paper's Table 3"), (normalized, "D⁻¹(A + I) — row normalised")),
    ):
        offset = index * (14 * cell + 108) + left
        squares = []
        for row in range(14):
            for column in range(14):
                value = float(data[row, column])
                if value <= 0:
                    continue
                squares.append(
                    f'<rect x="{offset + column * cell:.1f}" '
                    f'y="{top + row * cell:.1f}" width="{cell - 1.5:.1f}" '
                    f'height="{cell - 1.5:.1f}" rx="2" '
                    f'fill="var(--fig-accent, #2f7fd1)" '
                    f'fill-opacity="{0.18 + 0.82 * min(value, 1.0):.3f}">'
                    f"<title>{symbols[row]} → {symbols[column]} = {value:.3f}</title>"
                    f"</rect>"
                )
        labels = "".join(
            f'<g transform="translate({offset + i * cell + cell / 2 + 2:.1f},{top - 6:.1f}) '
            f'rotate(-90)">'
            + _mono(0, 0, symbols[i], size=8.5, anchor="start", opacity=0.7)
            + "</g>"
            for i in range(14)
        ) + "".join(
            _mono(offset - 6, top + i * cell + cell / 2 + 3, symbols[i],
                  size=8.5, anchor="end", opacity=0.7)
            for i in range(14)
        )
        panels.append(
            _text(offset + 14 * cell / 2, top - 58, title, size=13, weight="600")
            + "".join(squares)
            + labels
        )

    return _open(880, top + 14 * cell + 20) + "".join(panels) + "</svg>"


def draw_reach() -> str:
    """How far apart every pair of sensors is, measured against what three graph layers reach."""
    matrix, symbols = build_physics_adjacency()
    report = adjacency_report(matrix, symbols)
    histogram: dict[int, int] = dict(report["distance_histogram"])  # type: ignore[arg-type]
    layers = 3
    beyond = pairs_beyond_reach(matrix, symbols, layers)

    total = sum(histogram.values())
    left, base, height = 180.0, 280.0, 200.0
    bar_w, gap = 92.0, 40.0

    bars = []
    for index, (distance, count) in enumerate(sorted(histogram.items())):
        x = left + index * (bar_w + gap)
        bar_h = height * count / max(histogram.values())
        reachable = distance <= layers
        colour = (
            "var(--fig-accent, #2f7fd1)" if reachable
            else "var(--fig-warn, #c2521f)"
        )
        bars.append(
            f'<rect x="{x:.1f}" y="{base - bar_h:.1f}" width="{bar_w:g}" '
            f'height="{bar_h:.1f}" rx="5" fill="{colour}" fill-opacity="0.82" />'
            + _mono(x + bar_w / 2, base - bar_h - 10, str(count), size=14,
                    weight="600")
            + _text(x + bar_w / 2, base + 22,
                    f"{distance} edge" + ("s" if distance != 1 else ""), size=12)
            + _text(x + bar_w / 2, base + 40,
                    f"{100 * count / total:.0f} % of pairs", size=10, opacity=0.55)
            + _text(x + bar_w / 2, base + 60,
                    f"{'within' if reachable else 'beyond'} {_word(layers)} layers",
                    size=10, weight="600", fill=colour)
        )

    names = ", ".join(f"{a} and {b}" for a, b, _ in beyond)
    return (
        _open(_WIDTH, base + 116)
        + _text(_WIDTH / 2, 40, f"How far apart the {total} sensor pairs are", size=16,
                weight="600")
        + "".join(bars)
        + (
            _text(_WIDTH / 2, base + 96,
                  f"The {_word(len(beyond))} pair{'s' if len(beyond) != 1 else ''} "
                  f"beyond {_word(layers)} layers: {names}.",
                  size=12, opacity=0.72)
            if beyond
            else ""
        )
        + "</svg>"
    )


# --------------------------------------------------------------------------
# The label, the filter and the window — these read the real NASA files
# --------------------------------------------------------------------------


def _require_data() -> Path:
    """The raw data directory, or an explanation of how to get the files."""
    directory = raw_data_dir()
    if not (directory / "train_FD001.txt").is_file():
        raise DataMissing(
            "This figure is drawn from the real FD001 file, and "
            "data/raw/train_FD001.txt is not present. This project never "
            "substitutes invented signals. Download the Turbofan Engine "
            "Degradation Simulation Data Set from the NASA Prognostics Center "
            "of Excellence repository and put the three FD001 files in "
            "data/raw/, then reload this page."
        )
    return directory


def _one_engine(unit: int = 1) -> tuple[pd.DataFrame, int]:
    """One engine's real history from FD001, and how many cycles it ran."""
    from ..data.loading import load_subset

    _require_data()
    data = load_subset("FD001", data_dir=raw_data_dir())
    frame = data.train[data.train["unit"] == unit]
    return frame, int(frame["cycle"].max())


def _cycle_axis(unit: int = 1) -> str:
    """The horizontal axis title of a figure that plots one training engine of FD001."""
    return f"flight cycle of engine {unit} (FD001 training data)"


def _axes(
    left: float,
    top: float,
    width: float,
    height: float,
    x_label: str,
    y_label: str,
) -> str:
    """The two lines and two titles every plotted figure sits inside."""
    return (
        f'<line x1="{left}" y1="{top + height}" x2="{left + width}" '
        f'y2="{top + height}" stroke="var(--fig-axis, #8a93a0)" stroke-width="1.2" />'
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + height}" '
        f'stroke="var(--fig-axis, #8a93a0)" stroke-width="1.2" />'
        + _text(left + width / 2, top + height + 40, x_label, size=12, opacity=0.7)
        + f'<g transform="translate({left - 46},{top + height / 2}) rotate(-90)">'
        + _text(0, 0, y_label, size=12, opacity=0.7)
        + "</g>"
    )


def draw_rul_curve() -> str:
    """The piecewise-linear target, on the true length of a real engine."""
    _, total = _one_engine(1)
    rul_max = 125
    curve = piecewise_rul_curve(total, rul_max)

    left, top, width, height = 90.0, 60.0, 700.0, 300.0
    to_x = lambda c: left + width * (c - 1) / max(total - 1, 1)  # noqa: E731
    to_y = lambda r: top + height * (1 - r / max(total - 1, rul_max))  # noqa: E731

    points = " ".join(f"{to_x(i):.1f},{to_y(float(v)):.1f}" for i, v in enumerate(curve, start=1))
    knee = total - rul_max

    naive = (
        f'<polyline data-curve="raw" points="{to_x(1):.1f},{to_y(total - 1):.1f} '
        f'{to_x(total):.1f},{to_y(0):.1f}" fill="none" '
        f'stroke="var(--fig-muted, #9aa3b0)" stroke-width="1.6" '
        f'stroke-dasharray="6 4" />'
    )

    ticks = "".join(
        _mono(left - 10, to_y(value) + 4, str(value), size=10, anchor="end", opacity=0.6)
        + f'<line x1="{left - 5}" y1="{to_y(value):.1f}" x2="{left}" '
        f'y2="{to_y(value):.1f}" stroke="var(--fig-axis, #8a93a0)" />'
        for value in (0, 50, 100, 125, 150, total - 1)
    ) + "".join(
        _mono(to_x(value), top + height + 20, str(value), size=10, opacity=0.6)
        for value in (1, 50, 100, 150, total)
        if value <= total
    )

    return (
        _open(_WIDTH, top + height + 60)
        + _text(_WIDTH / 2, 24, f"train_FD001.txt · engine 1 · recorded cycles 1-{total}", size=13)
        + _axes(left, top, width, height, _cycle_axis(1), "remaining life (cycles)")
        + ticks
        + naive
        + f'<line x1="{to_x(knee):.1f}" y1="{to_y(rul_max)}" x2="{to_x(knee):.1f}" '
        f'y2="{top + height}" stroke="var(--fig-warn, #c2521f)" '
        f'stroke-width="1.2" stroke-dasharray="3 3" opacity="0.7" />'
        + f'<polyline data-curve="capped" points="{points}" fill="none" '
        f'stroke="var(--fig-accent, #2f7fd1)" stroke-width="2.6" '
        f'stroke-linejoin="round" />'
        + _text(to_x(knee / 2), to_y(rul_max) - 14, "held at the ceiling", size=12,
                fill="var(--fig-accent, #2f7fd1)", weight="600")
        + _text(to_x(knee) + 8, to_y(rul_max) + 22, f"cycle {knee}: {rul_max} left", size=11,
                anchor="start", fill="var(--fig-warn, #c2521f)")
        + _text(to_x(total * 0.76), to_y(rul_max * 0.72), "both curves coincide after the ceiling",
                size=12, fill="var(--fig-accent, #2f7fd1)", weight="600")
        + _text(to_x(total * 0.35), to_y(total - 20), f"Dashed: {total} - cycle (before capping)",
                size=11, opacity=0.8)
        + _text(to_x(total * 0.23), to_y(75), f"Solid: min({total} - cycle, {rul_max})",
                size=11, fill="var(--fig-accent, #2f7fd1)")
        + "</svg>"
    )


def draw_smoothing() -> str:
    """One real sensor trace, before and after the noise filter of step 5."""
    from ..data.smoothing import ewma_series

    frame, _ = _one_engine(1)
    column = symbol_to_column("T50")
    raw = frame[column].to_numpy(dtype=float)
    smooth = ewma_series(raw, 0.5)

    left, top, width, height = 90.0, 60.0, 700.0, 300.0
    low, high = float(raw.min()), float(raw.max())
    pad = (high - low) * 0.08 or 1.0
    low, high = low - pad, high + pad
    to_x = lambda i: left + width * i / max(len(raw) - 1, 1)  # noqa: E731
    to_y = lambda v: top + height * (1 - (v - low) / (high - low))  # noqa: E731

    def path(values: Sequence[float]) -> str:
        return " ".join(f"{to_x(i):.1f},{to_y(float(v)):.1f}" for i, v in enumerate(values))

    jitter_before = float(np.abs(np.diff(raw)).mean())
    jitter_after = float(np.abs(np.diff(smooth)).mean())
    removed = 100.0 * (1 - jitter_after / jitter_before)

    ticks = "".join(
        _mono(left - 10, to_y(value) + 4, f"{value:.0f}", size=10, anchor="end",
              opacity=0.6)
        for value in np.linspace(low + pad, high - pad, 5)
    )

    return (
        _open(_WIDTH, top + height + 84)
        + _axes(left, top, width, height, _cycle_axis(1), "T50 (degrees Rankine)")
        + ticks
        + f'<polyline points="{path(raw)}" fill="none" '
        f'stroke="var(--fig-muted, #9aa3b0)" stroke-width="1.2" opacity="0.85" />'
        + f'<polyline points="{path(smooth)}" fill="none" '
        f'stroke="var(--fig-accent, #2f7fd1)" stroke-width="2.4" />'
        + _text(left + 12, top + 18, "raw reading", size=12, anchor="start",
                fill="var(--fig-muted, #9aa3b0)", weight="600")
        + _text(left + 12, top + 36, "after the filter (alpha = 0.5)", size=12,
                anchor="start", fill="var(--fig-accent, #2f7fd1)", weight="600")
        + _text(
            _WIDTH / 2,
            top + height + 70,
            f"Average step between neighbouring cycles: {jitter_before:.3f} before, "
            f"{jitter_after:.3f} after — {removed:.0f} % of the jitter removed.",
            size=12,
            opacity=0.7,
        )
        + "</svg>"
    )


def draw_windowing() -> str:
    """The sliding window of step 8, animated over a real engine's history."""
    frame, _ = _one_engine(1)
    column = symbol_to_column("T50")
    values = frame[column].to_numpy(dtype=float)
    window = 30

    left, top, width, height = 90.0, 50.0, 700.0, 230.0
    low, high = float(values.min()), float(values.max())
    pad = (high - low) * 0.1 or 1.0
    to_x = lambda i: left + width * i / max(len(values) - 1, 1)  # noqa: E731
    to_y = lambda v: top + height * (1 - (v - low + pad) / (high - low + 2 * pad))  # noqa: E731

    trace = " ".join(f"{to_x(i):.1f},{to_y(float(v)):.1f}" for i, v in enumerate(values))
    window_width = width * (window - 1) / max(len(values) - 1, 1)
    travel = width - window_width

    box = (
        f'<rect x="{left:.1f}" y="{top - 10:.1f}" width="{window_width:.1f}" '
        f'height="{height + 20:.1f}" rx="4" fill="var(--fig-accent, #2f7fd1)" '
        f'fill-opacity="0.14" stroke="var(--fig-accent, #2f7fd1)" '
        f'stroke-width="1.8">'
        f'<animate attributeName="x" from="{left:.1f}" to="{left + travel:.1f}" '
        f'dur="9s" repeatCount="indefinite" /></rect>'
    )
    marker = (
        f'<line x1="{left + window_width:.1f}" y1="{top - 16:.1f}" '
        f'x2="{left + window_width:.1f}" y2="{top + height + 16:.1f}" '
        f'stroke="var(--fig-warn, #c2521f)" stroke-width="2.4">'
        f'<animate attributeName="x1" from="{left + window_width:.1f}" '
        f'to="{left + width:.1f}" dur="9s" repeatCount="indefinite" />'
        f'<animate attributeName="x2" from="{left + window_width:.1f}" '
        f'to="{left + width:.1f}" dur="9s" repeatCount="indefinite" /></line>'
    )

    return (
        _open(_WIDTH, top + height + 84)
        + _axes(left, top, width, height, _cycle_axis(1), "T50")
        + f'<polyline points="{trace}" fill="none" '
        f'stroke="var(--fig-muted, #9aa3b0)" stroke-width="1.6" />'
        + box
        + marker
        + _text(left + window_width / 2, top - 20,
                "the window the model receives", size=11.5,
                fill="var(--fig-accent, #2f7fd1)")
        + _text(
            _WIDTH / 2,
            top + height + 70,
            "The orange line is the last cycle of the window.",
            size=11.5,
            opacity=0.55,
        )
        + "</svg>"
    )


# --------------------------------------------------------------------------
# The network and the explanation
# --------------------------------------------------------------------------


def draw_architecture() -> str:
    """Every layer of the w/o LSTM network, with the shape and the learned numbers each really has."""
    from ..config import PreprocessingConfig
    from ..models.estgnn import ESTGNN

    matrix, _ = build_physics_adjacency()
    # With no stage named, the network keeps only each window's last cycle:
    # the configuration this project calls w/o LSTM.
    model = ESTGNN(
        normalize_adjacency(matrix, method="row"),
        window_size=PreprocessingConfig().window_size,
    )
    rows = model.layer_summary()
    # layer_summary folds the temporal stage into Table 4's Input row, which
    # learns nothing here; its box names the configuration on its second line.
    if rows[0]["layer"] != "Input":
        raise ValueError(
            f"layer_summary no longer starts with the Input row, but with {rows[0]['layer']}."
        )
    rows[0] = {**rows[0], "activation": "w/o LSTM"}

    # The boxes shrink to fit the figure's width, because the number of layers
    # depends on how many graph layers the network has.
    box_height, gap, margin = 96.0, 20.0, 24.0
    box_width = min(96.0, (_WIDTH - 2 * margin - (len(rows) - 1) * gap) / len(rows))
    left = (_WIDTH - (len(rows) * box_width + (len(rows) - 1) * gap)) / 2
    top = 100.0

    blocks = []
    for index, row in enumerate(rows):
        x = left + index * (box_width + gap)
        is_graph = str(row["type"]) == "GCN"
        colour = (
            "var(--fig-accent, #2f7fd1)" if is_graph else "var(--fig-lpt, #1c7a5e)"
        )
        if int(row["parameters"]) == 0:
            colour = "var(--fig-muted, #9aa3b0)"
        arrow = (
            f'<path d="M{x - gap + 4:.1f} {top + box_height / 2:.1f} '
            f'h{gap - 12:.1f}" stroke="var(--fig-axis, #8a93a0)" stroke-width="1.6" '
            f'marker-end="url(#arrow)" />'
            if index
            else ""
        )
        # A layer with no activation, such as Flatten, leaves its second line empty.
        second = "" if str(row["activation"]) == "-" else str(row["activation"])
        blocks.append(
            arrow
            + f'<rect x="{x:.1f}" y="{top:.1f}" width="{box_width:g}" '
            f'height="{box_height:g}" rx="8" fill="{colour}" fill-opacity="0.14" '
            f'stroke="{colour}" stroke-width="1.8" />'
            + _text(x + box_width / 2, top + 26, str(row["layer"]), size=13,
                    weight="600")
            + _text(x + box_width / 2, top + 45, second, size=10.5, opacity=0.65)
            + _mono(x + box_width / 2, top + 68, str(row["out"]).replace("B, ", ""),
                    size=9.5, opacity=0.8)
            + _mono(x + box_width / 2, top + 86,
                    f"{int(row['parameters']):,}".replace(",", " "), size=10,
                    weight="600", fill=colour)
            + _text(x + box_width / 2, top + box_height + 22,
                    "graph" if is_graph else "", size=10, opacity=0.5)
        )

    defs = (
        '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 0 L 10 5 L 0 10 z" fill="var(--fig-axis, #8a93a0)" />'
        "</marker></defs>"
    )

    return (
        _open(_WIDTH, top + box_height + 44, defs)
        + _text(_WIDTH / 2, 40, "The network of the paper's Table 4", size=16,
                weight="600")
        + _text(_WIDTH / 2, 64, "Each box shows what comes out of it, and how "
                "many numbers it learns", size=12, opacity=0.65)
        + "".join(blocks)
        + "</svg>"
    )


def _architecture_block(x: float, y: float, columns: int, rows: int, colour: str) -> str:
    """Draw a sensor-by-feature grid with a shallow raised edge."""
    width, height, depth = max(26, columns * 1.65), rows * 15, 17
    out = (
        f'<path d="M{x} {y} l{depth} {-depth} h{width} l{-depth} {depth} Z" '
        f'fill="{colour}" fill-opacity="0.45" stroke="{colour}" stroke-width="0.8"/>'
        f'<path d="M{x + width} {y} l{depth} {-depth} v{height} l{-depth} {depth} Z" '
        f'fill="{colour}" fill-opacity="0.85" stroke="{colour}" stroke-width="0.8"/>'
        f'<rect x="{x}" y="{y}" width="{width}" height="{height}" '
        f'fill="{colour}" fill-opacity="0.64" stroke="{colour}"/>'
    )
    for row in range(1, rows):
        out += (f'<path d="M{x} {y + row * 15} h{width}" '
                'stroke="var(--fig-bg)" stroke-opacity="0.5" stroke-width="0.8"/>')
    for column in range(1, columns):
        out += (f'<path d="M{x + width * column / columns} {y} v{height}" '
                'stroke="var(--fig-bg)" stroke-opacity="0.3" stroke-width="0.55"/>')
    return out


def draw_architecture_overview() -> str:
    """Illustrate the default model with sensor graphs and connected output units."""
    from ..config import PreprocessingConfig
    from ..models.estgnn import ESTGNN

    matrix, symbols = build_physics_adjacency()
    model = ESTGNN(normalize_adjacency(matrix, method="row"),
                   window_size=PreprocessingConfig().window_size)
    rows = model.layer_summary()
    blue, rose, purple, gold, green = "#6f9fc7", "#d69ba8", "#b294d2", "#d6b74f", "#99b66a"
    centres = [70, 220, 373, 526, 680, 842, 979]
    defs = ('<title id="architecture-overview-title">From sensor readings to remaining life</title>'
            '<desc id="architecture-overview-desc">The default network without LSTM. '
            'Each graph has fourteen sensor nodes and the connections used by the model. '
            'After three graph layers with ReLU, the sensor values become one list, then fully connected layers '
            'produce one prediction. Only some list entries, units and connections are drawn.</desc>'
            '<defs><marker id="architecture-overview-arrow" viewBox="0 0 10 10" refX="9" refY="5" '
            'markerWidth="5" markerHeight="5" orient="auto">'
            '<path d="M0 0 L10 5 L0 10 Z" fill="var(--fig-axis)"/></marker></defs>')
    out = (_open(1120, 548, defs)
           .replace('role="img"', 'role="img" aria-labelledby="architecture-overview-title architecture-overview-desc"'))
    for left, right, label, colour in [(12, 140, "Input", blue),
                                       (150, 935, "Hidden layers", gold),
                                       (945, 1110, "Output", green)]:
        points = f"{left},20 {right - 19},20 {right},42 {right - 19},64 {left},64 {left + 19},42"
        out += (f'<polygon points="{points}" fill="{colour}" fill-opacity="0.24"/>'
                + _text((left + right) / 2 + 5, 48, label, size=20, weight="600"))

    titles = ["Sensor input", "GCN-1", "GCN-2", "GCN-3", "Flatten", "FC-1", "FC-2"]
    subtitles = ["Last reading", "ReLU", "ReLU", "ReLU", "One list", "ReLU", "Sigmoid"]
    widths = [model.in_features, *(layer.out_features for layer in model.graph_layers)]
    for index, (row, centre, title, subtitle) in enumerate(zip(rows, centres, titles, subtitles, strict=True)):
        count = int(row["parameters"])
        shape = str(row["out"]).replace("B, ", "")
        colour = [blue, rose, rose, rose, purple, gold, green][index]
        out += (f'<g data-architecture-layer="{html.escape(str(row["layer"]))}" '
                f'data-parameters="{count}" data-shape="{html.escape(shape)}">'
                + _text(centre, 107, title, size=18, weight="600")
                + _text(centre, 132, subtitle, size=14, opacity=0.75))
        if index < 4:
            width = max(26, widths[index] * 1.65)
            if index == 0:
                out += _architecture_block(centre - width / 2 - 8.5, 190,
                                           widths[index], model.n_nodes, colour)
            else:
                angles = np.linspace(-np.pi / 2, 3 * np.pi / 2, model.n_nodes, endpoint=False)
                points = [(centre + 61 * np.cos(angle), 295 + 89 * np.sin(angle)) for angle in angles]
                for a in range(model.n_nodes):
                    for b in range(a + 1, model.n_nodes):
                        if matrix[a, b] or matrix[b, a]:
                            ax, ay = points[a]
                            bx, by = points[b]
                            out += (f'<path data-graph-edge="{symbols[a]} {symbols[b]}" '
                                    f'd="M{ax:.2f} {ay:.2f} L{bx:.2f} {by:.2f}" '
                                    'stroke="var(--fig-axis)" stroke-opacity="0.5" stroke-width="1"/>')
                for symbol, (node_x, node_y) in zip(symbols, points, strict=True):
                    out += (f'<circle data-sensor="{symbol}" cx="{node_x:.2f}" cy="{node_y:.2f}" '
                            f'r="6" fill="{rose}" stroke="var(--fig-bg)" stroke-width="1.2">'
                            f'<title>{symbol}</title></circle>')
            if index < 3:
                start = centre + (width / 2 + 15 if index == 0 else 70)
                end = centres[index + 1] - 70
                out += (f'<path d="M{start} 295 H{end}" stroke="var(--fig-axis)" '
                        'stroke-width="1.8" fill="none" marker-end="url(#architecture-overview-arrow)"/>')
            dimensions = f"{model.n_nodes} \u00d7 {widths[index]}"
            meaning = ""
        elif index == 4:
            for offset, y in enumerate([181, 209, 237, 265, 321, 349, 377]):
                out += (f'<rect x="{centre - 13}" y="{y}" width="26" height="22" rx="3" '
                        f'fill="{purple}" fill-opacity="{0.55 + (offset % 2) * 0.15}"/>')
            out += _text(centre, 310, "⋮", size=24, fill=purple)
            for start_y, end_y in [(206, 193), (295, 276), (384, 388)]:
                out += (f'<path d="M{centres[3] + 70} {start_y} L{centre - 25} {end_y}" '
                        f'stroke="{rose}" stroke-width="2" fill="none" '
                        'marker-end="url(#architecture-overview-arrow)"/>')
            dimensions, meaning = str(model.flattened_size), "numbers"
        elif index == 5:
            for source_y in [192, 248, 360, 388]:
                for dest_y in [185, 229, 273, 329, 373, 417]:
                    out += (f'<path d="M{centres[4] + 14} {source_y} L{centre - 16} {dest_y}" '
                            f'stroke="{purple}" stroke-opacity="0.34" stroke-width="1"/>')
            for y in [185, 229, 273, 329, 373, 417]:
                out += (f'<path d="M{centre + 16} {y} L{centres[6] - 23} 300" '
                        f'stroke="{gold}" stroke-width="1.4" stroke-opacity="0.8"/>'
                        f'<circle cx="{centre}" cy="{y}" r="16" fill="{gold}" '
                        'fill-opacity="0.6"/>')
            out += _text(centre, 309, "⋮", size=24, fill=gold)
            dimensions, meaning = str(model.fc1.out_features), "numbers"
        else:
            out += (f'<circle cx="{centre}" cy="300" r="24" fill="{green}" fill-opacity="0.7"/>'
                    f'<path d="M{centre + 29} 300 H1042" stroke="var(--fig-axis)" '
                    'stroke-width="1.8" marker-end="url(#architecture-overview-arrow)"/>'
                    + _text(1067, 247, "Remaining", size=15, weight="600")
                    + _text(1067, 268, "life", size=15, weight="600")
                    + _text(1067, 306, "RUL", size=19, weight="600", fill="var(--fig-ink)")
                    + _text(1067, 335, "in cycles", size=14)
                    + _text(centre, 369, "Sigmoid → 0 to 1", size=14)
                    + _text(centre, 392, f"then \u00d7 {model.rul_max}", size=14))
            dimensions, meaning = str(model.fc2.out_features), "fraction"
        out += (_text(centre, 456, dimensions, size=23, weight="600")
                + _text(centre, 478, meaning, size=15, opacity=0.75)
                + _text(centre, 507, f'{count:,}'.replace(',', ' ') + " learned", size=16, weight="600")
                + '</g>')

    out += (_text(20, 535, "Default model: last reading per sensor (w/o LSTM).",
                  size=14, anchor="start", opacity=0.8) + '</svg>')
    return ('<div class="architecture-overview-scroll" tabindex="0" role="region" '
            'aria-label="Network architecture; scroll horizontally on a narrow screen">' + out + '</div>'
            '<p class="architecture-overview-caption">GCN = graph convolution; FC = fully connected. '
            'Each graph has the same sensors and connections. Sizes show sensors \u00d7 numbers per sensor. '
            'Only some entries and connections are shown after flattening. '
            '“Learned” counts the weights and added constants adjusted during training.</p>')


def draw_shapley() -> str:
    """What a Shapley value averages over, drawn for a three-player example."""
    players = ("A", "B", "C")
    orders = list(itertools.permutations(players))

    # The rows are about 350 wide with their notes, so this centres them.
    left, top, row_height = 290.0, 96.0, 44.0
    cell, gap = 56.0, 12.0

    rows = []
    for index, order in enumerate(orders):
        y = top + index * row_height
        rows.append(_mono(left - 22, y + 21, f"#{index + 1}", size=11,
                          anchor="end", opacity=0.5))
        for position, player in enumerate(order):
            x = left + position * (cell + gap)
            highlight = player == "B"
            colour = (
                "var(--fig-accent, #2f7fd1)" if highlight
                else "var(--fig-muted, #9aa3b0)"
            )
            rows.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell:g}" height="{32:g}" '
                f'rx="5" fill="{colour}" fill-opacity="{0.85 if highlight else 0.2:g}" '
                f'stroke="{colour}" stroke-width="1.4" />'
                + _mono(x + cell / 2, y + 21, player, size=13, weight="600",
                        fill="#ffffff" if highlight else "var(--fig-ink, #1a1a1a)")
            )
        before = order[: order.index("B")]
        rows.append(
            _text(
                left + 3 * (cell + gap) + 16,
                y + 21,
                "B joins " + (f"after {', '.join(before)}" if before else "first"),
                size=11.5,
                anchor="start",
                opacity=0.7,
            )
        )

    return (
        _open(_WIDTH, top + len(orders) * row_height + 12)
        + _text(_WIDTH / 2, 40, "A Shapley value is an average over every "
                "joining order", size=16, weight="600")
        + "".join(
            _text(left + position * (cell + gap) + cell / 2, top - 10, word,
                  size=10.5, opacity=0.55)
            for position, word in enumerate(("first", "second", "third"))
        )
        + "".join(rows)
        + "</svg>"
    )


# --------------------------------------------------------------------------
# The engine and its sensors: where each sits, and which columns are kept
# --------------------------------------------------------------------------


def draw_engine() -> str:
    """A turbofan drawn to place the sensors, with each station named."""
    # Where each station sits along the flow path is chosen here; which
    # sensors sit at it is read from the station field of the sensor table.
    along_the_flow: tuple[tuple[float, str], ...] = (
        (120, "Fan inlet"),
        (232, "LPC outlet"),
        (348, "HPC outlet"),
        (452, "Combustor"),
        (556, "HPT cooling"),
        (664, "LPT outlet"),
        (760, "LPT cooling"),
    )
    stations = [
        (x, name, tuple(sensor.symbol for sensor in SENSORS if sensor.station == name))
        for x, name in along_the_flow
    ]
    empty = [name for _, name, symbols in stations if not symbols]
    if empty:
        raise ValueError(f"No sensor in the sensor table sits at the station(s) {empty}.")
    axis_y = 232.0
    body = (
        f'<path d="M100 {axis_y - 86} L200 {axis_y - 62} L720 {axis_y - 40} '
        f'L800 {axis_y - 52} L800 {axis_y + 52} L720 {axis_y + 40} '
        f'L200 {axis_y + 62} L100 {axis_y + 86} Z" '
        f'fill="var(--fig-muted, #9aa3b0)" fill-opacity="0.12" '
        f'stroke="var(--fig-axis, #8a93a0)" stroke-width="1.6" />'
        f'<path d="M210 {axis_y - 30} L710 {axis_y - 20} L710 {axis_y + 20} '
        f'L210 {axis_y + 30} Z" fill="var(--fig-hpc, #c2521f)" '
        f'fill-opacity="0.14" stroke="var(--fig-axis, #8a93a0)" '
        f'stroke-width="1.2" />'
        f'<rect x="112" y="{axis_y - 78}" width="14" height="156" rx="7" '
        f'fill="var(--fig-fan, #2f7fd1)" fill-opacity="0.5" />'
        f'<rect x="430" y="{axis_y - 24}" width="46" height="48" rx="6" '
        f'fill="var(--fig-burn, #b3261e)" fill-opacity="0.35" />'
    )

    flow = (
        f'<path d="M60 {axis_y} L96 {axis_y}" stroke="var(--fig-axis, #8a93a0)" '
        f'stroke-width="2" marker-end="url(#arrow2)" />'
        + _text(58, axis_y - 12, "air in", size=11, anchor="end", opacity=0.6)
        + f'<path d="M806 {axis_y} L846 {axis_y}" '
        f'stroke="var(--fig-axis, #8a93a0)" stroke-width="2" '
        f'marker-end="url(#arrow2)" />'
        + _text(848, axis_y - 12, "thrust", size=11, anchor="end", opacity=0.6)
    )

    marks = []
    for index, (x, name, symbols) in enumerate(stations):
        above = index % 2 == 0
        tip = axis_y - 96 if above else axis_y + 96
        label_y = tip - 44 if above else tip + 20
        colour = _STATION_HUE.get(name, "var(--fig-accent, #2f7fd1)")
        kept = [s for s in symbols if s in PAPER_SENSOR_SYMBOLS]
        dropped = [s for s in symbols if s not in PAPER_SENSOR_SYMBOLS]
        marks.append(
            f'<line x1="{x}" y1="{axis_y - 70 if above else axis_y + 70}" '
            f'x2="{x}" y2="{tip}" stroke="{colour}" stroke-width="1.4" '
            f'stroke-dasharray="3 3" />'
            f'<circle cx="{x}" cy="{axis_y - 70 if above else axis_y + 70}" r="4" '
            f'fill="{colour}" />'
            + _text(x, label_y, name, size=11, weight="600", fill=colour)
            + _mono(x, label_y + 16, " ".join(kept), size=11, weight="600")
            + _mono(x, label_y + 31, " ".join(dropped), size=10, opacity=0.4)
        )

    defs = (
        '<defs><marker id="arrow2" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 0 L 10 5 L 0 10 z" fill="var(--fig-axis, #8a93a0)" />'
        "</marker></defs>"
    )

    return (
        _open(_WIDTH, 486, defs)
        + _text(_WIDTH / 2, 34, "Where the sensors sit", size=16, weight="600")
        + body
        + flow
        + "".join(marks)
        + _text(_WIDTH / 2, 424, "Bold names are among the 14 the paper keeps; "
                "faded ones are dropped.", size=11, opacity=0.55)
        + _text(_WIDTH / 2, 441, "Six of the 14 are not drawn: the shaft speeds "
                "(Nf, NRf, Nc), the bypass duct (P15, BPR) and the bleed system "
                "(htBleed).", size=11, opacity=0.55)
        + _text(_WIDTH / 2, 457, "They belong to a shaft, the bypass duct or the "
                "bleed system, not to one station on the flow path drawn here.",
                size=11, opacity=0.55)
        + _text(_WIDTH / 2, 476, "Schematic, drawn for this page. It is not a "
                "figure from the paper and is not to scale.", size=10.5,
                opacity=0.42)
        + "</svg>"
    )


def draw_sensor_selection() -> str:
    """Move the real selected column names into a second schematic table."""
    width, step, left = 940, 42, 26
    column_height = 124
    out = (_open(width, 400).replace('class="figure-svg"', 'class="figure-svg sensor-selection"', 1)
           + '<title>Selecting sensor columns</title><desc>Twenty-one raw sensor columns above; '
           'the fourteen model input columns move below, retaining their height, every five seconds. '
           'Cells are empty schematic rows, not generated readings.</desc>'
           + _text(left, 25, "Raw sensor table: all 21 sensor columns", anchor="start", size=15)
           + _text(left, 237, "Model input table: selected columns, same row order", anchor="start", size=15))
    kept = set(PAPER_SENSOR_SYMBOLS)
    for index, sensor in enumerate(SENSORS):
        x = left + index * step
        colour = 'var(--fig-accent)' if sensor.symbol in kept else 'var(--fig-axis)'
        out += f'<g class="select-source {"is-kept" if sensor.symbol in kept else "is-excluded"}">'
        out += f'<rect x="{x}" y="44" width="{step - 2}" height="{column_height}" rx="3" fill="{colour}" fill-opacity=".08" stroke="{colour}"/>'
        out += f'<text transform="translate({x + 24},106) rotate(-90)" fill="{colour}" font-size="11">{sensor.symbol}</text>'
        for y in (116, 133, 150):
            out += f'<path d="M{x} {y}h{step - 2}" stroke="{colour}" stroke-opacity=".3"/>'
        out += '</g>'
        if sensor.symbol not in kept:
            continue
        target = left + PAPER_SENSOR_SYMBOLS.index(sensor.symbol) * 63
        out += f'<g class="select-picked" style="--from-x:{x}px;--to-x:{target}px">'
        out += f'<rect width="{step - 2}" height="{column_height}" rx="3" fill="var(--fig-bg)" stroke="var(--fig-accent)"/>'
        out += f'<text transform="translate(24,62) rotate(-90)" fill="var(--fig-accent)" font-size="11">{sensor.symbol}</text>'
        out += '<path d="M0 72h40M0 89h40M0 106h40" stroke="var(--fig-accent)" stroke-opacity=".3"/></g>'
    return out + '</svg>'


# --------------------------------------------------------------------------
# The preprocessing steps, and notebook 01 that runs them end to end
# --------------------------------------------------------------------------


def draw_pipeline() -> str:
    """The eight preprocessing steps and the shape the data has after each."""
    # Each note is two short lines: on one line, neighbouring notes ran into
    # each other at the width the pages draw this figure.
    steps: tuple[tuple[str, str, tuple[str, str]], ...] = (
        ("1", "Load", ("three text files", "→ one table")),
        ("2", "Diagnose", ("which sensors", "never move")),
        ("3", "Select", ("keep 14, in", "Table 3's order")),
        ("4", "Cap", ("hold the label", "at 125")),
        ("5", "Smooth", ("backward-looking", "filter")),
        ("6", "Split", ("by engine, before", "any statistic")),
        ("7", "Rescale", ("training engines", "only")),
        ("8", "Window", ("30 cycles →", "one example")),
    )
    box_w, box_h, gap = 88.0, 82.0, 18.0
    left = (_WIDTH - (len(steps) * box_w + (len(steps) - 1) * gap)) / 2
    top = 76.0

    blocks = []
    for index, (number, name, what) in enumerate(steps):
        x = left + index * (box_w + gap)
        leak_critical = number in ("5", "6", "7")
        colour = (
            "var(--fig-warn, #c2521f)" if leak_critical
            else "var(--fig-accent, #2f7fd1)"
        )
        arrow = (
            f'<path d="M{x - gap + 3:.1f} {top + box_h / 2:.1f} h{gap - 10:.1f}" '
            f'stroke="var(--fig-axis, #8a93a0)" stroke-width="1.5" '
            f'marker-end="url(#arrow3)" />'
            if index
            else ""
        )
        blocks.append(
            arrow
            + f'<rect x="{x:.1f}" y="{top:.1f}" width="{box_w:g}" height="{box_h:g}" '
            f'rx="8" fill="{colour}" fill-opacity="0.12" stroke="{colour}" '
            f'stroke-width="1.6" />'
            + _mono(x + box_w / 2, top + 22, number, size=11, opacity=0.55)
            + _text(x + box_w / 2, top + 42, name, size=13, weight="600")
            + "".join(
                _text(x + box_w / 2, top + box_h + 20 + line * 14, words, size=10.5,
                      opacity=0.6)
                for line, words in enumerate(what)
            )
        )

    defs = (
        '<defs><marker id="arrow3" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 0 L 10 5 L 0 10 z" fill="var(--fig-axis, #8a93a0)" />'
        "</marker></defs>"
    )

    return (
        _open(_WIDTH, top + box_h + 98, defs)
        + _text(_WIDTH / 2, 40, "The eight preprocessing steps", size=16,
                weight="600")
        + "".join(blocks)
        + _text(_WIDTH / 2, top + box_h + 76, "The three in orange are the "
                "leakage-critical ones", size=12, weight="600",
                fill="var(--fig-warn, #c2521f)")
        + "</svg>"
    )


def _spaced(value: int) -> str:
    """A count with a space every three digits, as the figures and the Learn pages print it."""
    return f"{value:,}".replace(",", " ")


def _map_band(x: float, y: float, width: float, number: str, name: str, colour: str) -> str:
    """One step of the notebook, as a band holding its number and its name."""
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:g}" height="26" '
        f'rx="6" fill="{colour}" fill-opacity="0.11" stroke="{colour}" '
        f'stroke-width="1.3" />'
        + _mono(x + 16, y + 18, number, size=11, weight="600", fill=colour)
        + _text(x + 34, y + 18, name, size=12.5, anchor="start", weight="600")
    )


def _map_lines(x: float, y: float, lines: Sequence[str], colour: str) -> str:
    """The measured state a step leaves behind, one short line at a time."""
    return "".join(
        _text(
            x,
            y + index * 14.5,
            line,
            size=10.5,
            anchor="start",
            fill=colour if index == 0 else "var(--fig-ink, #1a1a1a)",
            weight="600" if index == 0 else "400",
            opacity=1.0 if index == 0 else 0.62,
        )
        for index, line in enumerate(lines)
    )


def draw_notebook_map() -> str:
    """Notebook 01 from the three raw files to the five saved ones, with the count each step leaves."""
    from ..config import PreprocessingConfig
    from ..data.pipeline import run_preprocessing
    from ..data.sensors import PAPER_SENSOR_COLUMNS, UNIT_COL

    _require_data()
    config = PreprocessingConfig()
    prepared = run_preprocessing(config, data_dir=raw_data_dir(), keep_frames=True)

    raw = prepared.raw
    assert raw is not None and prepared.frames is not None  # keep_frames=True
    splits = prepared.diagnostics["splits"]
    graph = prepared.diagnostics["graph"]
    sensors = prepared.diagnostics["sensor_diagnostics"]
    assert isinstance(splits, dict) and isinstance(graph, dict) and isinstance(sensors, dict)

    n_raw_rows = len(raw.train)
    n_raw_test_rows = len(raw.test)
    n_engines = int(raw.train[UNIT_COL].nunique())
    n_test_engines = int(raw.test[UNIT_COL].nunique())
    longest_life = int(raw.train["rul"].max())
    at_ceiling = float((raw.train["rul"] > config.rul_max).mean())

    n_sensors = sum(len(sensors[kind]) for kind in ("constant", "low_resolution", "informative"))
    # A sensor that moves but takes too few distinct values, with how many it takes.
    coarse = [
        f"{symbol} takes only {_word(int(raw.train[symbol_to_column(symbol)].nunique()))} "
        "distinct values (finding F-01)"
        for symbol in sensors["low_resolution"]
    ]

    fitting_engines = list(splits["train_engines"])
    held_back = list(splits["validation_engines"])
    columns = list(PAPER_SENSOR_COLUMNS)
    scaled = prepared.frames["train"]
    is_fitting = scaled[UNIT_COL].isin(fitting_engines)
    fitted_on = scaled[is_fitting][columns].to_numpy()
    test_scaled = prepared.frames["test"][columns].to_numpy()
    conditions = int(prepared.diagnostics["n_operating_conditions"])  # type: ignore[call-overload]

    n_train = len(prepared.train)
    n_validation = len(prepared.validation)
    n_windows = n_train + n_validation
    n_test = len(prepared.test)
    # Every engine's first window_size - 1 cycles have too little history
    # behind them to be the last cycle of a window, so they never end one.
    no_window = n_raw_rows - n_windows
    stride = f"{config.window_stride} cycle" + ("s" if config.window_stride != 1 else "")

    accent = "var(--fig-accent, #2f7fd1)"
    warn = "var(--fig-warn, #c2521f)"
    paper = "var(--fig-lpc, #6b4fbb)"

    left, lane_gap = 46.0, 20.0
    band_w = _WIDTH - 2 * left
    lane_w = (band_w - lane_gap) / 2
    right_lane = left + lane_w + lane_gap

    steps: tuple[tuple[str, str, str, list[str], list[str]], ...] = (
        (
            "1", "Load", accent,
            [
                f"{_spaced(n_raw_rows)} rows and {raw.train.shape[1]} columns, "
                f"{n_engines} engines",
                "each engine runs to failure, so life left is counted back",
                f"from its own last cycle: {longest_life} down to 0",
            ],
            [
                f"{_spaced(n_raw_test_rows)} rows and {raw.test.shape[1]} columns, "
                f"{n_test_engines} engines",
                "recording stops early, so life left is cycles to the",
                "cut-off plus the number RUL_FD001.txt gives for that engine",
            ],
        ),
        (
            "2", "Diagnose", accent,
            [
                "; ".join([
                    f"{len(sensors['constant'])} of the {n_sensors} sensors never move at all",
                    *coarse,
                ]),
            ],
            [],
        ),
        (
            "3", "Select", paper,
            [
                f"{n_sensors} sensor columns → {len(columns)}, in the order the paper's "
                "Table 3 uses",
            ],
            [],
        ),
        (
            "4", "Cap", accent,
            [
                f"labels {longest_life} … 0  →  {config.rul_max} … 0",
                f"{100 * at_ceiling:.1f} % of rows now sit at the ceiling",
            ],
            [],
        ),
        (
            "5", "Smooth", warn,
            [
                f"strength {config.smoothing_alpha}, one engine at a time, reading only "
                "backwards (assumption A-04); row counts unchanged",
            ],
            [],
        ),
        (
            "6", "Split", warn,
            [
                f"{n_engines} engines → {len(fitting_engines)} to learn from "
                f"+ {len(held_back)} held back",
            ],
            ["untouched: the test engines were never in this pool"],
        ),
        (
            "7", "Rescale", warn,
            [
                f"{len(columns)} means and {len(columns)} spreads, from the "
                f"{len(fitting_engines)} learning engines alone",
                f"values land in [{fitted_on.min():+.2f}, {fitted_on.max():+.2f}]; "
                f"FD001 has {conditions} operating condition"
                + ("s" if conditions != 1 else ""),
            ],
            [
                f"the same {len(columns)} pairs applied unchanged: "
                f"[{test_scaled.min():+.2f}, {test_scaled.max():+.2f}]",
            ],
        ),
        (
            "8", "Window", accent,
            [
                f"every {config.window_size}-cycle window, moving {stride} at a time "
                f"→ {_spaced(n_windows)}",
                f"{_spaced(no_window)} of {_spaced(n_raw_rows)} rows are too early to end one",
            ],
            [
                f"one window per engine, its last {config.window_size} cycles → {n_test}",
            ],
        ),
        # The three boxes under this band are what the split leaves, so the
        # band itself carries no lines.
        ("↳", "Apply the split", accent, [], []),
    )

    y = 116.0
    body: list[str] = []
    for number, name, colour, train_lines, test_lines in steps:
        body.append(
            f'<path d="M{_WIDTH / 2:.1f} {y - 14:.1f} v10" '
            f'stroke="var(--fig-axis, #8a93a0)" stroke-width="1.4" '
            f'marker-end="url(#mapArrow)" />'
        )
        body.append(_map_band(left, y, band_w, number, name, colour))
        top = y + 44
        rows = max(len(train_lines), len(test_lines))
        body.append(_map_lines(left + 14, top, train_lines, colour))
        if test_lines:
            body.append(_map_lines(right_lane + 14, top, test_lines, colour))
            body.append(
                f'<line x1="{right_lane - lane_gap / 2:.1f}" y1="{top - 16:.1f}" '
                f'x2="{right_lane - lane_gap / 2:.1f}" '
                f'y2="{top + 14.5 * rows - 6:.1f}" '
                f'stroke="var(--fig-edge, #c3cad4)" stroke-width="1" />'
            )
        y = top + rows * 14.5 + 16 if rows else y + 42

    # The three sets the notebook ends with.
    results = (
        ("training", n_train, accent),
        ("held back", n_validation, accent),
        ("test", n_test, warn),
    )
    box_w = (band_w - 2 * 16) / 3
    for index, (label, count, colour) in enumerate(results):
        x = left + index * (box_w + 16)
        body.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{box_w:.1f}" height="52" '
            f'rx="7" fill="{colour}" fill-opacity="0.13" stroke="{colour}" '
            f'stroke-width="1.4" />'
            + _text(x + box_w / 2, y + 21, label, size=11.5, weight="600")
            + _mono(x + box_w / 2, y + 39,
                    f"({_spaced(count)}, {graph['n_nodes']}, "
                    f"{config.window_size})", size=12,
                    weight="600", fill=colour)
        )

    # The graph, which is read from the paper rather than from the engines.
    y += 76
    reach = (
        "every sensor reachable from every other"
        if graph["is_connected"]
        else "not every sensor reachable from every other"
    )
    body.append(
        f'<rect x="{left:.1f}" y="{y:.1f}" width="{band_w:g}" height="58" '
        f'rx="8" fill="{paper}" fill-opacity="0.08" stroke="{paper}" '
        f'stroke-width="1.3" stroke-dasharray="5 4" />'
        + _text(left + 16, y + 22, "The sensor graph", size=12,
                anchor="start", weight="600", fill=paper)
        + _text(left + 16, y + 42,
                f"Table 3 of the paper, transcribed: {graph['n_nodes']} by "
                f"{graph['n_nodes']}, {reach}. It never touches the engine data.",
                size=10.5, anchor="start", opacity=0.68)
    )

    y += 84
    body.append(
        f'<path d="M{_WIDTH / 2:.1f} {y - 22:.1f} v12" '
        f'stroke="var(--fig-axis, #8a93a0)" stroke-width="1.4" '
        f'marker-end="url(#mapArrow)" />'
        + _text(_WIDTH / 2, y + 4, "Every claim above re-checked, then saved to "
                "data/processed/", size=12, weight="600")
        + _mono(_WIDTH / 2, y + 24,
                "windows.npz · adjacency.npz · normalization_statistics.csv "
                "· config.yaml · diagnostics.json", size=10, opacity=0.6)
    )

    height = y + 44
    defs = (
        '<defs><marker id="mapArrow" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="5" markerHeight="5" orient="auto-start-reverse">'
        '<path d="M 0 0 L 10 5 L 0 10 z" fill="var(--fig-axis, #8a93a0)" />'
        "</marker></defs>"
    )

    header = (
        _text(_WIDTH / 2, 40, "What notebook 01 does", size=16, weight="600")
        + _text(left + 14, 72, "train_FD001.txt", size=11.5, anchor="start",
                weight="600", fill=accent)
        + _text(right_lane + 14, 72, "test_FD001.txt  +  RUL_FD001.txt",
                size=11.5, anchor="start", weight="600", fill=warn)
        + _text(_WIDTH / 2, 94, "All eight steps are section 4 of the notebook.",
                size=10.5, opacity=0.55)
    )

    return _open(_WIDTH, height, defs) + header + "".join(body) + "</svg>"


# --------------------------------------------------------------------------
# Two of the paper's own figures, drawn again: Fig. 5 recomputed from the
# FD001 training file, and Fig. 2's LSTM cell redrawn
# --------------------------------------------------------------------------


def correlation_table() -> tuple[list[str], np.ndarray]:
    """The correlation between every pair of columns of FD001's training file, laid out as the paper's Fig. 5."""
    from ..data.loading import load_subset
    from ..data.sensors import CYCLE_COL, OP_SETTING_COLS, UNIT_COL

    _require_data()
    frame = load_subset("FD001", data_dir=raw_data_dir()).train
    # The paper's figure keeps the two operating settings that vary in FD001
    # and drops the third with the sensors that never change.
    settings = [column for column in OP_SETTING_COLS if frame[column].nunique() > 1][:2]
    kept = [UNIT_COL, CYCLE_COL, *settings]
    labels = [*kept, *PAPER_SENSOR_SYMBOLS]
    columns = [*kept, *(symbol_to_column(symbol) for symbol in PAPER_SENSOR_SYMBOLS)]
    matrix = frame[columns].corr(method="pearson").to_numpy(dtype=float)
    return labels, matrix


def _diverging(value: float) -> str:
    """White at zero, deepening to red above and blue below, like the paper's Fig. 5."""
    strength = min(1.0, abs(float(value)))
    target = (178, 24, 43) if value >= 0 else (33, 102, 172)
    red, green, blue = (round(255 - (255 - channel) * strength) for channel in target)
    return f"rgb({red},{green},{blue})"


def draw_correlation() -> str:
    """The paper's Fig. 5, recomputed: eighteen columns of FD001 against each other."""
    labels, matrix = correlation_table()
    count = len(labels)
    cell, left, top = 34.0, 112.0, 24.0
    size = cell * count
    bar_x = left + size + 26
    total_height = top + size + 64

    out = _open(_WIDTH, total_height) + (
        '<defs><linearGradient id="corr-scale" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0" stop-color="rgb(178,24,43)"/>'
        '<stop offset="0.5" stop-color="rgb(255,255,255)"/>'
        '<stop offset="1" stop-color="rgb(33,102,172)"/></linearGradient></defs>'
    )
    for row, row_label in enumerate(labels):
        y = top + row * cell
        out += _text(left - 8, y + cell / 2 + 3.5, row_label, size=10, anchor="end")
        for column in range(count):
            value = float(matrix[row, column])
            x = left + column * cell
            out += (
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell}" height="{cell}" '
                f'fill="{_diverging(value)}" stroke="var(--fig-bg, #ffffff)" stroke-width="1">'
                f"<title>{html.escape(row_label)} against {html.escape(labels[column])}: "
                f"{value:.3f}</title></rect>"
                + _mono(x + cell / 2, y + cell / 2 + 3, f"{value:.2f}", size=7.5,
                        fill="#ffffff" if abs(value) > 0.55 else "#16191d")
            )
    for column, column_label in enumerate(labels):
        x = left + column * cell + cell / 2
        out += (
            f'<g transform="translate({x:.1f},{top + size + 10:.1f}) rotate(-50)">'
            + _text(0, 0, column_label, size=10, anchor="end")
            + "</g>"
        )
    out += (
        f'<rect x="{bar_x}" y="{top}" width="16" height="{size}" fill="url(#corr-scale)" '
        f'stroke="var(--fig-edge, #c3cad4)" stroke-width="1"/>'
    )
    for tick in (1.0, 0.5, 0.0, -0.5, -1.0):
        y = top + size * (1 - tick) / 2
        out += _mono(bar_x + 22, y + 3.5, f"{tick:+.2f}", size=9, anchor="start", opacity=0.7)
    return out + "</svg>"


def draw_lstm_cell() -> str:
    """One LSTM cell, as the paper's Fig. 2 draws it and its Equations 1 to 6 describe it."""
    ink = "var(--fig-ink, #16191d)"
    wire_colour = "var(--fig-axis, #8a93a0)"
    accent = "var(--fig-accent, #1f5fa8)"
    memory = "var(--fig-lpc, #6b4fbb)"
    green = "var(--fig-lpt, #1c7a5e)"
    warm = "var(--fig-warn, #c2521f)"

    def wire(x1: float, y1: float, x2: float, y2: float, colour: str = wire_colour,
             arrow: bool = False, width: float = 1.7) -> str:
        head = ' marker-end="url(#lstm-head)"' if arrow else ""
        return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{colour}" '
                f'stroke-width="{width}"{head} />')

    def gate(cx: float, cy: float, symbol: str, label: str, colour: str) -> str:
        # The name sits inside the box, so the wire arriving from below never
        # runs through it.
        return (
            f'<rect x="{cx - 43}" y="{cy - 23}" width="86" height="46" rx="8" '
            f'fill="{colour}" fill-opacity="0.14" stroke="{colour}" stroke-width="1.6" />'
            + _text(cx, cy - 2, symbol, size=12.5, weight="700", fill=colour)
            + _text(cx, cy + 14, label, size=9, opacity=0.75)
        )

    def op(cx: float, cy: float, symbol: str) -> str:
        return (
            f'<circle cx="{cx}" cy="{cy}" r="13" fill="var(--fig-bg, #ffffff)" '
            f'stroke="{ink}" stroke-width="1.6" />'
            + _text(cx, cy + 5.5, symbol, size=15, weight="700")
        )

    out = _open(_WIDTH, 476) + (
        '<defs><marker id="lstm-head" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        f'<path d="M0,0 L10,5 L0,10 z" fill="{wire_colour}"/></marker></defs>'
    )
    # The cell itself.
    out += (f'<rect x="150" y="98" width="570" height="322" rx="18" fill="{accent}" '
            f'fill-opacity="0.05" stroke="{accent}" stroke-width="1.6" />'
            + _text(435, 84, "one LSTM cell, at one cycle t", size=12.5, weight="600",
                    fill=accent))
    # The memory line along the top, from the last cycle to this one.
    out += (
        _text(52, 154, "C(t-1)", size=13, weight="700", fill=memory)
        + wire(88, 150, 237, 150, memory, width=2.4)
        + op(250, 150, "⊗")
        + wire(263, 150, 372, 150, memory, width=2.4)
        + op(385, 150, "⊕")
        + wire(398, 150, 790, 150, memory, arrow=True, width=2.4)
        + _text(818, 154, "C(t)", size=13, weight="700", fill=memory)
        + _text(385, 126, "new memory (4)", size=10.5, opacity=0.7)
    )
    # The three gates and the candidate, fed from the joined input below.
    out += (
        gate(250, 300, "sigmoid", "forget gate (1)", warm)
        + gate(340, 300, "sigmoid", "input gate (2)", green)
        + gate(430, 300, "tanh", "candidate C̃ (3)", green)
        + gate(620, 300, "sigmoid", "output gate (5)", accent)
        + wire(250, 277, 250, 165, warm, arrow=True)
        + wire(340, 277, 377, 233, green)
        + wire(430, 277, 393, 233, green)
        + op(385, 222, "⊗")
        + wire(385, 209, 385, 165, green, arrow=True)
    )
    # The output: the new memory squashed, then scaled by the output gate.
    out += (
        wire(540, 150, 540, 205, memory, arrow=True)
        + f'<rect x="512" y="207" width="56" height="30" rx="7" fill="{memory}" '
        f'fill-opacity="0.14" stroke="{memory}" stroke-width="1.6" />'
        + _text(540, 227, "tanh", size=13, weight="700", fill=memory)
        + wire(568, 222, 605, 222, memory)
        + op(620, 222, "⊗")
        + wire(620, 277, 620, 237, accent, arrow=True)
        + wire(633, 222, 790, 222, accent, arrow=True, width=2.2)
        + _text(818, 226, "h(t)", size=13, weight="700", fill=accent)
        + _text(700, 210, "output (6)", size=10.5, opacity=0.7)
    )
    # The joined input: the last output and this cycle's reading.
    out += (
        _text(52, 354, "h(t-1)", size=13, weight="700", fill=accent)
        + _text(52, 396, "x(t)", size=13, weight="700")
        + wire(88, 350, 160, 350, accent, width=2)
        + wire(88, 392, 160, 392, ink, width=2)
        + wire(160, 392, 160, 350, ink, width=2)
        + wire(160, 350, 640, 350, ink, width=2)
        + "".join(wire(x, 350, x, 325, ink, arrow=True) for x in (250, 340, 430, 620))
        + _text(400, 372, "[h(t-1), x(t)]: the last output and this cycle's reading, joined",
                size=10.5, opacity=0.7)
    )
    # What the two operation symbols and the bracketed numbers mean.
    out += _text(_WIDTH / 2, 456,
                 "⊗ multiplies element by element; ⊕ adds. Equation numbers are the paper's.",
                 size=11.5, opacity=0.7)
    return out + "</svg>"


# --------------------------------------------------------------------------
# The FD001 training engines, drawn for the C-MAPSS page: how long they
# lived, how each sensor drifts towards failure, and what the correlations
# between the sensors measure
# --------------------------------------------------------------------------

# How the sensor table writes a unit, and how a figure prints it.
_UNIT_LABEL = {"degR": "°R", "psia": "psia", "rpm": "rpm", "pps/psi": "pps/psi", "lbm/s": "lbm/s", "-": ""}


def training_engines() -> pd.DataFrame:
    """Every row of FD001's training file, read the way the C-MAPSS page reads it."""
    from ..data.loading import read_cmapss_frame

    return read_cmapss_frame(_require_data() / "train_FD001.txt")


def engine_lives(frame: pd.DataFrame | None = None) -> pd.Series:
    """How many cycles each FD001 training engine ran, from its first record to its failure."""
    frame = training_engines() if frame is None else frame
    return frame.groupby("unit")["cycle"].max()


def sensor_readings(frame: pd.DataFrame | None = None) -> pd.DataFrame:
    """The 14 sensors of the paper's Table 3, one row per flight, named by their symbols."""
    frame = training_engines() if frame is None else frame
    columns = [symbol_to_column(symbol) for symbol in PAPER_SENSOR_SYMBOLS]
    return frame[columns].set_axis(list(PAPER_SENSOR_SYMBOLS), axis=1)


def flight_to_flight_changes(frame: pd.DataFrame | None = None) -> pd.DataFrame:
    """Each reading minus the same engine's reading one flight earlier; an engine's first flight has none."""
    frame = training_engines() if frame is None else frame
    readings = sensor_readings(frame)
    return readings.groupby(frame["unit"].to_numpy()).diff().dropna()


def drift_directions(frame: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per sensor: on how many engines the last 20 readings average above, below or level with the first 20."""
    frame = training_engines() if frame is None else frame
    readings = sensor_readings(frame)
    by_engine = readings.assign(unit=frame["unit"].to_numpy()).groupby("unit")
    change = by_engine.tail(20).groupby("unit").mean() - by_engine.head(20).groupby("unit").mean()
    return pd.DataFrame({
        "sensor": list(PAPER_SENSOR_SYMBOLS),
        "engines where it rises": (change > 0).sum().to_numpy(),
        "engines where it falls": (change < 0).sum().to_numpy(),
        "engines where it stays level": (change == 0).sum().to_numpy(),
        "distinct values": readings.nunique().to_numpy(),
    })


def sensor_noise_table(frame: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per sensor: the spread of its readings, the spread of its flight-to-flight scatter, and the share left to the slow drift."""
    frame = training_engines() if frame is None else frame
    variance = sensor_readings(frame).var()
    # The slow drift barely moves between two neighbouring flights, so a
    # change from one flight to the next is the difference of two unrelated
    # scatter draws, whose variance is twice the scatter's own.
    scatter = flight_to_flight_changes(frame).var() / 2
    return pd.DataFrame({
        "sensor": list(PAPER_SENSOR_SYMBOLS),
        "spread of the readings": np.sqrt(variance).to_numpy(),
        "spread of the scatter": np.sqrt(scatter).to_numpy(),
        "share of the slow drift": (1 - scatter / variance).to_numpy(),
    })


def sensor_correlations(frame: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The 14 sensors' Pearson correlations over FD001's training file: of the readings, and of their flight-to-flight changes."""
    frame = training_engines() if frame is None else frame
    return sensor_readings(frame).corr(), flight_to_flight_changes(frame).corr()


def noise_limit_table(frame: pd.DataFrame | None = None) -> pd.DataFrame:
    """Every pair of the 14 sensors: the size of its correlation, and the largest size the two sensors' scatter allows."""
    frame = training_engines() if frame is None else frame
    readings, _ = sensor_correlations(frame)
    share = sensor_noise_table(frame).set_index("sensor")["share of the slow drift"]
    rows = []
    for first, second in itertools.combinations(PAPER_SENSOR_SYMBOLS, 2):
        rows.append({
            "pair": f"{first} and {second}",
            "correlation": float(readings.loc[first, second]),
            "noise limit": float(np.sqrt(share[first] * share[second])),
        })
    table = pd.DataFrame(rows)
    table["size ÷ limit"] = table["correlation"].abs() / table["noise limit"]
    return table


def _pair_group(pair: str) -> str:
    """Which of the noise-limit figure's three groups a pair such as "Nc and T50" belongs to."""
    first, _, second = pair.partition(" and ")
    if "Nc" in (first, second):
        return "Nc"
    if "P15" in (first, second):
        return "P15"
    return "other"


def draw_lifetimes() -> str:
    """The 100 FD001 training engines, one dot each, placed at the cycle where each failed."""
    lives = engine_lives().sort_values(kind="stable")
    left, width = 70.0, 740.0
    low, high = 120.0, 370.0
    to_x = lambda c: left + width * (c - low) / (high - low)  # noqa: E731
    radius, pitch = 4.5, 10.0
    ink_soft = "var(--ink-soft, #4a525e)"

    # Each dot goes at its engine's exact life, on the lowest level where it
    # overlaps no dot already placed, so dots pile up where lives crowd.
    placed: list[list[float]] = []
    levels: dict[int, int] = {}
    for unit, life in lives.items():
        x = to_x(float(life))
        level = 0
        while level < len(placed) and any(abs(x - other) < pitch for other in placed[level]):
            level += 1
        if level == len(placed):
            placed.append([])
        placed[level].append(x)
        levels[unit] = level
    labels_y = 24.0
    base = labels_y + 22 + len(placed) * pitch
    dot_y = lambda unit: base - radius - 1 - levels[unit] * pitch  # noqa: E731
    dots = "".join(
        f'<circle cx="{to_x(float(life)):.1f}" cy="{dot_y(unit):.1f}" r="{radius}" '
        f'fill="var(--fig-accent, #1f5fa8)" stroke="var(--panel, #f6f7f9)" stroke-width="1">'
        f"<title>Engine {unit}: failed after {life} cycles</title></circle>"
        for unit, life in lives.items()
    )

    median = float(lives.median())
    shortest, longest = lives.idxmin(), lives.idxmax()

    def leader(x: float, bottom: float) -> str:
        return (f'<line x1="{x:.1f}" y1="{labels_y + 6}" x2="{x:.1f}" y2="{bottom:.1f}" '
                f'stroke="var(--fig-axis, #8a93a0)" stroke-width="1" />')

    ticks = "".join(
        f'<line x1="{to_x(c):.1f}" y1="{base}" x2="{to_x(c):.1f}" y2="{base + 5}" '
        f'stroke="var(--fig-axis, #8a93a0)" stroke-width="1" />'
        + _mono(to_x(c), base + 19, str(c), size=11, fill=ink_soft)
        for c in range(150, 351, 50)
    )
    return (
        _open(_WIDTH, base + 54)
        + f'<line x1="{left}" y1="{base}" x2="{left + width}" y2="{base}" '
        f'stroke="var(--fig-axis, #8a93a0)" stroke-width="1" />'
        + ticks
        + f'<line x1="{to_x(median):.1f}" y1="{labels_y + 6}" x2="{to_x(median):.1f}" y2="{base}" '
        f'stroke="var(--fig-ink, #16191d)" stroke-width="1" stroke-dasharray="4 3" />'
        + leader(to_x(float(lives[shortest])), dot_y(shortest) - radius - 2)
        + leader(to_x(float(lives[longest])), dot_y(longest) - radius - 2)
        + dots
        + _text(to_x(median) + 6, labels_y, f"half had failed by cycle {median:.0f}", size=12,
                anchor="start")
        + _text(to_x(float(lives[shortest])) - 4, labels_y,
                f"shortest: engine {shortest}, {lives[shortest]} cycles", size=12, anchor="start",
                fill=ink_soft)
        + _text(to_x(float(lives[longest])) + 4, labels_y,
                f"longest: engine {longest}, {lives[longest]} cycles", size=12, anchor="end",
                fill=ink_soft)
        + _text(left + width / 2, base + 42,
                "cycles from the engine's first record to its failure (train_FD001.txt, 100 engines)",
                size=12, fill=ink_soft)
        + "</svg>"
    )


def _points(xs: np.ndarray, ys: np.ndarray) -> str:
    """Coordinates as an SVG points list, one decimal each."""
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys, strict=True))


def _panel_y(values: np.ndarray, top: float, height: float, low: float, high: float) -> np.ndarray:
    """Where values land on a panel whose bottom edge is low and whose top edge is high."""
    return top + height * (1 - (np.asarray(values, dtype=float) - low) / (high - low))


def _nice_ticks(low: float, high: float, at_least: int = 2) -> tuple[list[float], int]:
    """Round values lying between low and high, at least so many of them, and the decimals needed to print them."""
    exponent = int(np.floor(np.log10(high - low))) + 1
    while True:
        for lead in (5, 2, 1):
            step = lead * 10.0**exponent
            first, last = int(np.ceil(low / step - 1e-9)), int(np.floor(high / step + 1e-9))
            if last - first + 1 >= at_least:
                return [k * step for k in range(first, last + 1)], max(0, -exponent)
        exponent -= 1


def draw_sensor_trends() -> str:
    """The 14 sensors over the last 128 cycles of every training engine, lined up at failure."""
    frame = training_engines()
    readings = sensor_readings(frame)
    lives = engine_lives(frame)
    shortest = int(lives.min())
    # Cycles before failure: 0 on an engine's last row, counting up backwards.
    before = (frame["unit"].map(lives) - frame["cycle"]).to_numpy()
    kept = before < shortest
    steps = np.arange(shortest - 1, -1, -1)
    engine_one = (frame["unit"] == 1).to_numpy() & kept

    columns, rows_of_panels = 5, 3
    label_w, plot_w, gap = 40.0, 116.0, 12.0
    title_h, plot_h, tick_h, row_gap = 20.0, 84.0, 18.0, 14.0
    margin = (_WIDTH - columns * (label_w + plot_w) - (columns - 1) * gap) / 2
    row_h = title_h + plot_h + tick_h + row_gap
    height = 10 + rows_of_panels * row_h + 22
    ink_soft = "var(--ink-soft, #4a525e)"
    out = _open(_WIDTH, height)
    units = {sensor.symbol: _UNIT_LABEL.get(sensor.unit, sensor.unit) for sensor in SENSORS}
    way = {}
    for row in drift_directions(frame).itertuples(index=False):
        rises, falls = row[1], row[2]
        way[row[0]] = (
            "two values" if row[4] == 2 else "rises" if rises == len(lives)
            else "falls" if falls == len(lives) else f"{rises} rise, {falls} fall"
        )

    for index, symbol in enumerate(PAPER_SENSOR_SYMBOLS):
        values = readings[symbol].to_numpy(dtype=float)
        by_step = pd.Series(values[kept]).groupby(before[kept])
        middle = by_step.median().reindex(steps).to_numpy()
        lower = by_step.quantile(0.1).reindex(steps).to_numpy()
        upper = by_step.quantile(0.9).reindex(steps).to_numpy()
        own = pd.Series(values[engine_one], index=before[engine_one]).reindex(steps).to_numpy()

        # A sensor recorded at two values only is drawn between those two.
        drawn_low = float(min(lower.min(), own.min(), values.min() if way[symbol] == "two values" else np.inf))
        drawn_high = float(max(upper.max(), own.max(), values.max() if way[symbol] == "two values" else -np.inf))
        pad = (drawn_high - drawn_low) * 0.06 or 0.01
        low, high = drawn_low - pad, drawn_high + pad
        column, row = index % columns, index // columns
        x0 = margin + column * (label_w + plot_w + gap) + label_w
        y0 = 10 + row * row_h + title_h
        xs = x0 + plot_w * (shortest - 1 - steps) / (shortest - 1)
        scale = (y0, plot_h, low, high)
        band = _points(np.concatenate([xs, xs[::-1]]),
                       _panel_y(np.concatenate([upper, lower[::-1]]), *scale))
        decimals = 0 if high - low > 20 else 2 if high - low > 0.2 else 3
        # The band's own numbers are in the hover text, since its pale fill is not
        # meant to be read against the plot behind it.
        unit, places = f" {units[symbol]}".rstrip(), decimals + 1
        hover = (
            f"{symbol}: the median of the 100 engines goes from {middle[0]:.{places}f}{unit}, "
            f"{shortest - 1} cycles before failure, to {middle[-1]:.{places}f}{unit} at the last "
            f"recorded cycle. The middle 80 of them lie between {lower[0]:.{places}f} and "
            f"{upper[0]:.{places}f} at the start and between {lower[-1]:.{places}f} and "
            f"{upper[-1]:.{places}f} at the end."
        )
        # Each printed value sits on its own grid line, at the height where
        # the panel draws that value.
        ticks, tick_places = _nice_ticks(drawn_low, drawn_high)
        tick_ys = _panel_y(np.array(ticks), *scale)
        printed = range(len(ticks)) if np.abs(np.diff(tick_ys)).min() >= 13 else (0, len(ticks) - 1)
        out += (
            _text(x0 - label_w + 4, y0 - 7, symbol, size=12, anchor="start", weight="600")
            + _text(x0 + plot_w, y0 - 7, f"{units[symbol]}  {way[symbol]}".strip(), size=11,
                    anchor="end", fill=ink_soft)
            + f'<g><title>{html.escape(hover)}</title>'
            f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{plot_w}" height="{plot_h}" '
            f'fill="var(--fig-bg, #ffffff)" stroke="var(--line, #dfe3e9)" stroke-width="1" />'
            + "".join(
                f'<line x1="{x0:.1f}" y1="{y:.1f}" x2="{x0 + plot_w:.1f}" y2="{y:.1f}" '
                f'stroke="var(--line, #dfe3e9)" stroke-width="1" />'
                for y in tick_ys
            )
            + f'<polygon points="{band}" fill="var(--fig-accent, #1f5fa8)" fill-opacity="0.18" />'
            f'<polyline points="{_points(xs, _panel_y(own, *scale))}" fill="none" '
            f'stroke="var(--ink-faint, #646d7a)" '
            f'stroke-width="1" stroke-linejoin="round" />'
            f'<polyline points="{_points(xs, _panel_y(middle, *scale))}" fill="none" '
            f'stroke="var(--fig-accent, #1f5fa8)" '
            f'stroke-width="2" stroke-linejoin="round" /></g>'
            + "".join(
                _mono(x0 - 4, tick_ys[k] + 3.5, f"{ticks[k]:.{tick_places}f}", size=10, anchor="end",
                      fill=ink_soft)
                for k in printed
            )
            + "".join(
                _mono(x0 + plot_w * (shortest - 1 - s) / (shortest - 1), y0 + plot_h + 13, str(s),
                      size=10, fill=ink_soft)
                for s in (120, 60, 0)
            )
        )

    # The fifteenth place holds the key.
    x0 = margin + 4 * (label_w + plot_w + gap) + 4
    y0 = 10 + 2 * row_h + title_h
    out += (
        _text(x0, y0 - 7, "How to read a panel", size=12, anchor="start", weight="600")
        + f'<rect x="{x0}" y="{y0 + 6}" width="22" height="12" fill="var(--fig-accent, #1f5fa8)" '
        f'fill-opacity="0.18" />'
        + _text(x0 + 30, y0 + 16, "middle 80 of the engines", size=11, anchor="start")
        + f'<line x1="{x0}" y1="{y0 + 36}" x2="{x0 + 22}" y2="{y0 + 36}" '
        f'stroke="var(--fig-accent, #1f5fa8)" stroke-width="2" />'
        + _text(x0 + 30, y0 + 40, "median of the engines", size=11, anchor="start")
        + f'<line x1="{x0}" y1="{y0 + 60}" x2="{x0 + 22}" y2="{y0 + 60}" '
        f'stroke="var(--ink-faint, #646d7a)" stroke-width="1" />'
        + _text(x0 + 30, y0 + 64, "engine 1, flight by flight", size=11, anchor="start")
        + _text(_WIDTH / 2, height - 8,
                f"cycles before failure, over the last {shortest} of every engine "
                f"(the shortest life); 0 is the last recorded cycle",
                size=12, fill=ink_soft)
    )
    return out + "</svg>"

def _signed(value: float, places: int = 2, plus: bool = False) -> str:
    """A number with a true minus sign, and no sign on a value that rounds to zero."""
    rounded = round(value, places)
    sign = "\u2212" if rounded < 0 else "+" if plus and rounded > 0 else ""
    return f"{sign}{abs(rounded):.{places}f}"


# The five steps of a correlation's tint: the size below which a step ends,
# how strongly the colour of its sign is laid on, and how much ink goes over it.
_CORRELATION_STEPS = ((0.2, 0.10, 0.0), (0.4, 0.25, 0.0), (0.6, 0.45, 0.0), (0.8, 0.85, 0.0), (np.inf, 1.0, 0.2))


def _correlation_tile(value: float, x: float, y: float, width: float, height: float) -> tuple[str, str]:
    """A tile tinted red above zero and blue below in five steps of strength, and the text colour that reads on it."""
    hue = "var(--fig-burn, #b3261e)" if value >= 0 else "var(--fig-accent, #1f5fa8)"
    # The step is chosen from the value as printed, so a tile showing 0.80
    # wears the colour the scale gives to 0.8.
    step = next(k for k, (limit, _, _) in enumerate(_CORRELATION_STEPS) if abs(round(value, 2)) < limit)
    _, tint, ink = _CORRELATION_STEPS[step]
    box = f'x="{x:.1f}" y="{y:.1f}" width="{width:g}" height="{height:g}" rx="2"'
    tile = (
        f'<rect {box} fill="var(--panel-2, #eceff3)" />'
        f'<rect {box} fill="{hue}" fill-opacity="{tint:g}" />'
        + (f'<rect {box} fill="var(--fig-ink, #16191d)" fill-opacity="{ink:g}" />' if ink else "")
    )
    return tile, "var(--fig-bg, #ffffff)" if step >= 3 else "var(--fig-ink, #16191d)"


def draw_sensor_correlations() -> str:
    """The correlation of every pair of the 14 sensors' readings, printed in a triangle of tinted tiles."""
    frame = training_engines()
    readings, _ = sensor_correlations(frame)
    labels = list(PAPER_SENSOR_SYMBOLS)
    count = len(labels)
    cell_w, cell_h, left, top = 46.0, 28.0, 70.0, 16.0
    bottom = top + (count - 1) * cell_h
    ink_soft = "var(--ink-soft, #4a525e)"
    out = _open(_WIDTH, bottom + 30)

    # Row and column of a tile are two different sensors, so the first row is
    # the second sensor and the last column the last but one: 91 tiles.
    pairs: dict[tuple[str, str], float] = {}
    for row in range(1, count):
        y = top + (row - 1) * cell_h
        out += _text(left - 8, y + cell_h / 2 + 3, labels[row], size=11, anchor="end")
        for column in range(row):
            value = float(readings.iloc[row, column])
            pairs[labels[column], labels[row]] = value
            x = left + column * cell_w
            tile, ink = _correlation_tile(value, x, y, cell_w - 2, cell_h - 2)
            out += (
                f"<g><title>{html.escape(labels[column])} and {html.escape(labels[row])}, readings: "
                f"{value:.3f}</title>{tile}"
                + _text(x + (cell_w - 2) / 2, y + cell_h / 2 + 3, _signed(value), size=11, fill=ink)
                + "</g>"
            )
    for column in range(count - 1):
        out += _text(left + column * cell_w + (cell_w - 2) / 2, bottom + 16, labels[column], size=11)

    # The empty corner above the triangle holds the title and the scale.
    x0, swatch = 470.0, 30.0
    strongest = max(pairs, key=lambda pair: abs(pairs[pair]))
    out += (
        _text(x0, top + 14, "How the readings of two sensors move together", size=13, anchor="start",
              weight="600")
        + _text(x0, top + 32, f"correlation of each pair over all {len(frame):,} rows of the file",
                size=11, anchor="start", fill=ink_soft)
    )
    scale_y = top + 52
    for k in range(10):
        tile, _ = _correlation_tile(-0.9 + 0.2 * k, x0 + k * swatch, scale_y, swatch - 2, 14)
        out += tile
    for k in range(11):
        out += _mono(x0 + k * swatch - 1, scale_y + 28, _signed(-1 + 0.2 * k, 1, plus=True), size=10,
                     fill=ink_soft)
    out += (
        _text(x0, scale_y + 46, "opposite directions", size=11, anchor="start", fill=ink_soft)
        + _text(x0 + 5 * swatch - 1, scale_y + 46, "unrelated", size=11, fill=ink_soft)
        + _text(x0 + 10 * swatch - 2, scale_y + 46, "same direction", size=11, anchor="end", fill=ink_soft)
        + _text(x0, scale_y + 76,
                f"Average size over the 91 pairs: {np.mean(np.abs(list(pairs.values()))):.2f}",
                size=12, anchor="start")
        + _text(x0, scale_y + 96,
                f"Strongest: {strongest[0]} and {strongest[1]}, {_signed(pairs[strongest])}",
                size=12, anchor="start")
        + _text(x0, scale_y + 124, "A tile sits where its two sensors' row and column meet:",
                size=11, anchor="start", fill=ink_soft)
        + _text(x0, scale_y + 140,
                f"T50's row and T24's column meet at {_signed(pairs['T24', 'T50'])}.",
                size=11, anchor="start", fill=ink_soft)
    )
    return out + "</svg>"

# The pair of sensors the C-MAPSS page follows from its arithmetic by hand to its last chart.
_EXAMPLE_PAIR = ("T50", "Ps30")
# FD001 records both of them to two decimals.
_EXAMPLE_STEP = 0.01


def _density(xs: np.ndarray, ys: np.ndarray, about_zero: bool, bins: int = 43) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """How many (x, y) points fall in each square of a grid whose squares are equally wide in units of each axis's spread."""
    step = _EXAMPLE_STEP
    # Every bin holds a whole number of recorded values, so no bin is fuller
    # than its neighbour only because one more value happens to fall in it.
    values_y = max(1, round(0.21 * ys.std() / step))
    values_x = max(1, round(values_y * step / ys.std() * xs.std() / step))
    edges = []
    for values, per_bin in ((xs, values_x), (ys, values_y)):
        centre = 0.0 if about_zero else round(values.mean() / step) * step
        centre += step / 2 if per_bin % 2 == 0 else 0.0
        edges.append(centre + per_bin * step * (np.arange(bins + 1) - bins / 2))
    counts, _, _ = np.histogram2d(xs, ys, bins=edges)
    return counts, edges[0], edges[1]


def _density_squares(counts: np.ndarray, x0: float, y0: float, side: float) -> str:
    """The occupied squares of a grid of counts, darker in eight steps where more points fall."""
    cell = side / counts.shape[0]
    level = np.ceil(8 * np.sqrt(counts / counts.max())).astype(int)
    out = ""
    for step in range(1, 9):
        squares = "".join(
            f"M{x0 + i * cell:.2f} {y0 + side - (j + 1) * cell:.2f}h{cell:.2f}v{cell:.2f}h-{cell:.2f}z"
            for i, j in zip(*np.nonzero(level == step), strict=True)
        )
        if squares:
            out += (f'<path d="{squares}" fill="var(--fig-accent, #1f5fa8)" '
                    f'fill-opacity="{0.1 + 0.9 * step / 8:.3f}" shape-rendering="crispEdges" />')
    return out


def _pair_cloud(xs: np.ndarray, ys: np.ndarray, x0: float, y0: float, side: float, about_zero: bool,
                x_title: str, y_title: str, words: str, hover: str) -> str:
    """One pair of series as a cloud of counted squares with its best straight line, on axes equally wide in spreads."""
    counts, x_edges, y_edges = _density(xs, ys, about_zero)
    to_x = lambda v: x0 + side * (v - x_edges[0]) / (x_edges[-1] - x_edges[0])  # noqa: E731
    to_y = lambda v: y0 + side * (1 - (v - y_edges[0]) / (y_edges[-1] - y_edges[0]))  # noqa: E731
    ink_soft = "var(--ink-soft, #4a525e)"
    r = float(np.corrcoef(xs, ys)[0, 1])
    slope = r * ys.std() / xs.std()
    ends = np.array([xs.min(), xs.max()])
    line = ys.mean() + slope * (ends - xs.mean())
    x_ticks, x_places = _nice_ticks(x_edges[0], x_edges[-1], at_least=4)
    y_ticks, y_places = _nice_ticks(y_edges[0], y_edges[-1], at_least=4)
    sign = (lambda v, places: _signed(v, places, plus=True)) if about_zero else (lambda v, places: f"{v:.{places}f}")
    out = (
        f"<g><title>{html.escape(hover)}</title>"
        f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{side:g}" height="{side:g}" fill="var(--fig-bg, #ffffff)" '
        f'stroke="var(--line, #dfe3e9)" stroke-width="1" />'
    )
    for tick in x_ticks:
        out += (f'<line x1="{to_x(tick):.1f}" y1="{y0:.1f}" x2="{to_x(tick):.1f}" y2="{y0 + side:.1f}" '
                f'stroke="var(--line, #dfe3e9)" stroke-width="1" />')
    for tick in y_ticks:
        out += (f'<line x1="{x0:.1f}" y1="{to_y(tick):.1f}" x2="{x0 + side:.1f}" y2="{to_y(tick):.1f}" '
                f'stroke="var(--line, #dfe3e9)" stroke-width="1" />')
    out += (
        _density_squares(counts, x0, y0, side)
        + f'<line x1="{to_x(ends[0]):.1f}" y1="{to_y(line[0]):.1f}" x2="{to_x(ends[1]):.1f}" '
        f'y2="{to_y(line[1]):.1f}" stroke="var(--fig-ink, #16191d)" stroke-width="1.5" />'
        + "</g>"
    )
    for tick in x_ticks:
        out += _mono(to_x(tick), y0 + side + 14, sign(tick, x_places), size=10, fill=ink_soft)
    for tick in y_ticks:
        out += _mono(x0 - 6, to_y(tick) + 3.5, sign(tick, y_places), size=10, anchor="end", fill=ink_soft)
    # The only words inside the frame stand in its upper left corner, which
    # both clouds leave empty; their outline in the background colour keeps
    # the grid's lines from running through the letters.
    return out + (
        _text(x0 + side / 2, y0 + side + 32, x_title, size=11, fill=ink_soft)
        + f'<g transform="translate({x0 - 44:.1f},{y0 + side / 2:.1f}) rotate(-90)">'
        + _text(0, 0, y_title, size=11, fill=ink_soft)
        + "</g>"
        + _text(x0 + 10, y0 + 21, f"correlation {_signed(r, plus=True)}", size=13, anchor="start",
                weight="600", halo=True)
        + _text(x0 + 10, y0 + 38, words, size=11, anchor="start", fill=ink_soft, halo=True)
    )


def _pair_strip(matrix: pd.DataFrame, what: str, x0: float, y0: float, width: float) -> str:
    """Every pair's correlation as one thin mark on a line from minus one to plus one, with the example pair pointed out."""
    labels = list(matrix.columns)
    to_x = lambda v: x0 + width * (v + 1) / 2  # noqa: E731
    ink_soft = "var(--ink-soft, #4a525e)"
    values = {(a, b): float(matrix.loc[a, b]) for a, b in itertools.combinations(labels, 2)}
    out = _text(x0, y0 - 26,
                f"correlation of all {len(values)} pairs of sensors: average size "
                f"{np.mean(np.abs(list(values.values()))):.2f}",
                size=11, anchor="start", fill=ink_soft)
    for (first, second), value in values.items():
        out += (
            f"<g><title>{html.escape(first)} and {html.escape(second)}, {what}: {value:.3f}</title>"
            f'<rect x="{to_x(value) - 3:.1f}" y="{y0:.1f}" width="6" height="22" fill="transparent" />'
            f'<rect x="{to_x(value) - 1:.1f}" y="{y0:.1f}" width="2" height="22" '
            f'fill="var(--fig-accent, #1f5fa8)" fill-opacity="0.55" /></g>'
        )
    example = values[_EXAMPLE_PAIR]
    x = to_x(example)
    near_end = example > 0.5
    out += (
        f'<polygon points="{x - 4:.1f},{y0 - 7:.1f} {x + 4:.1f},{y0 - 7:.1f} {x:.1f},{y0 - 1:.1f}" '
        f'fill="var(--fig-ink, #16191d)" />'
        + _text(x + 6 if near_end else x, y0 - 11,
                f"{_EXAMPLE_PAIR[0]} and {_EXAMPLE_PAIR[1]}: {_signed(example, plus=True)}", size=11,
                anchor="end" if near_end else "middle")
        + f'<line x1="{x0:.1f}" y1="{y0 + 24:.1f}" x2="{x0 + width:.1f}" y2="{y0 + 24:.1f}" '
        f'stroke="var(--fig-axis, #8a93a0)" stroke-width="1" />'
    )
    for tick in (-1.0, -0.5, 0.0, 0.5, 1.0):
        out += (
            f'<line x1="{to_x(tick):.1f}" y1="{y0 + 24:.1f}" x2="{to_x(tick):.1f}" y2="{y0 + 29:.1f}" '
            f'stroke="var(--fig-axis, #8a93a0)" stroke-width="1" />'
            + _mono(to_x(tick), y0 + 42, _signed(tick, 1, plus=True) if tick else "0", size=10, fill=ink_soft)
        )
    return out + (
        _text(x0, y0 + 58, "opposite", size=11, anchor="start", fill=ink_soft)
        + _text(x0 + width / 2, y0 + 58, "unrelated", size=11, fill=ink_soft)
        + _text(x0 + width, y0 + 58, "together", size=11, anchor="end", fill=ink_soft)
    )


def draw_sensor_changes() -> str:
    """One pair of sensors, then all 91, correlated twice: as readings, and as changes since the previous flight."""
    frame = training_engines()
    readings = sensor_readings(frame)
    changes = flight_to_flight_changes(frame)
    of_readings, of_changes = sensor_correlations(frame)
    first, second = _EXAMPLE_PAIR
    units = {sensor.symbol: _UNIT_LABEL.get(sensor.unit, sensor.unit) for sensor in SENSORS}
    side, top = 301.0, 94.0
    ink_soft = "var(--ink-soft, #4a525e)"
    out = _open(_WIDTH, top + side + 152) + _text(
        20, 22, "Sensor readings are correlated. Their changes from one flight to the next are not.",
        size=13, anchor="start", weight="600")
    # The key stands under the title, outside both frames, so that no word of it covers a square.
    out += (
        "".join(
            f'<rect x="{20 + 12 * place}" y="36" width="10" height="10" fill="var(--fig-accent, #1f5fa8)" '
            f'fill-opacity="{0.1 + 0.9 * step / 8:.3f}" />'
            for place, step in enumerate((1, 3, 5, 8))
        )
        + _text(74, 45, "stronger colour: more flights", size=11, anchor="start")
        + '<line x1="246" y1="41" x2="270" y2="41" stroke="var(--fig-ink, #16191d)" stroke-width="1.5" />'
        + _text(278, 45, "the straight line that fits best", size=11, anchor="start")
    )
    columns = (
        (96.0, "The readings", readings, of_readings, "readings", False,
         f"one pair as an example, {first} and {second}: {len(readings):,} flights",
         f"{first}, {units[first]}", f"{second}, {units[second]}", "high together, low together"),
        (523.0, "Their change since the previous flight", changes, of_changes, "changes", True,
         f"the same pair: {len(changes):,} changes",
         f"change in {first}, {units[first]}", f"change in {second}, {units[second]}", "no pattern"),
    )
    for x0, title, table, matrix, what, about_zero, about, x_title, y_title, words in columns:
        xs, ys = table[first].to_numpy(dtype=float), table[second].to_numpy(dtype=float)
        hover = (f"{first} against {second}, {what}: {len(table):,} points, "
                 f"correlation {float(matrix.loc[first, second]):.3f}")
        out += (
            _text(x0, top - 28, title, size=12, anchor="start", weight="600")
            + _text(x0, top - 12, about, size=11, anchor="start", fill=ink_soft)
            + _pair_cloud(xs, ys, x0, top, side, about_zero, x_title, y_title, words, hover)
            + _pair_strip(matrix, what, x0, top + side + 84, side)
        )
    return out + "</svg>"


def draw_drift_shares() -> str:
    """Each of the 14 sensors' variance split into its slow drift and its flight-to-flight scatter, largest drift first."""
    table = sensor_noise_table().sort_values("share of the slow drift", ascending=False, kind="stable")
    two_valued = set(drift_directions().query("`distinct values` == 2")["sensor"])
    left, width, top, pitch, thick = 110.0, 520.0, 66.0, 24.0, 14.0
    bottom = top + len(table) * pitch
    ink_soft = "var(--ink-soft, #4a525e)"
    accent = "var(--fig-accent, #1f5fa8)"
    out = _open(_WIDTH, bottom + 44) + (
        _text(20, 22, "How much of each sensor's variation is slow drift", size=13, anchor="start",
              weight="600")
        + f'<rect x="20" y="36" width="14" height="10" rx="2" fill="{accent}" />'
        + _text(40, 45, "slow drift", size=11, anchor="start")
        + f'<rect x="112" y="36" width="14" height="10" rx="2" fill="{accent}" fill-opacity="0.2" />'
        + _text(132, 45, "scatter from one flight to the next", size=11, anchor="start")
    )
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = left + width * tick
        out += (
            f'<line x1="{x:.1f}" y1="{top - 6:.1f}" x2="{x:.1f}" y2="{bottom:.1f}" '
            f'stroke="var(--line, #dfe3e9)" stroke-width="1" />'
            + _mono(x, bottom + 14, f"{tick:g}", size=10, fill=ink_soft)
        )
    for index, row in enumerate(table.itertuples(index=False)):
        symbol, share = row[0], float(row[3])
        y = top + index * pitch
        split = left + width * share
        out += (
            f"<g><title>{html.escape(symbol)}: slow drift {share:.3f} of the variance of its readings, "
            f"scatter from one flight to the next {1 - share:.3f}</title>"
            f'<rect x="{left - 100:.1f}" y="{y - 5:.1f}" width="{width + 150:g}" height="{pitch:g}" '
            f'fill="transparent" />'
            f'<rect x="{left:.1f}" y="{y:.1f}" width="{split - left - 1:.1f}" height="{thick:g}" rx="2" '
            f'fill="{accent}" />'
            f'<rect x="{split + 1:.1f}" y="{y:.1f}" width="{left + width - split - 1:.1f}" height="{thick:g}" '
            f'rx="2" fill="{accent}" fill-opacity="0.2" /></g>'
            + _text(left - 10, y + 11, symbol, size=12, anchor="end")
            + _mono(left + width + 10, y + 11, f"{share:.2f}", size=11, anchor="start")
            + (_text(left + width + 48, y + 11, "recorded at two values only", size=11, anchor="start",
                     fill=ink_soft) if symbol in two_valued else "")
        )
    return out + _text(left + width / 2, bottom + 34,
                       "share of the variance of the sensor's readings over the file",
                       size=12, fill=ink_soft) + "</svg>"


def draw_noise_limit() -> str:
    """Every pair of the 14 sensors: the size of its correlation against the largest size their scatter allows."""
    frame = training_engines()
    table = noise_limit_table(frame)
    table["group"] = table["pair"].map(_pair_group)
    shares = sensor_noise_table(frame).set_index("sensor")["share of the slow drift"]
    directions = drift_directions(frame).set_index("sensor")
    left, top, side = 96.0, 62.0, 400.0
    to_x = lambda v: left + side * v  # noqa: E731
    to_y = lambda v: top + side * (1 - v)  # noqa: E731
    ink, ink_soft = "var(--fig-ink, #16191d)", "var(--ink-soft, #4a525e)"

    def mark(x: float, y: float, group: str) -> str:
        ring = 'stroke="var(--fig-bg, #ffffff)" stroke-width="1.5"'
        if group == "other":
            return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="var(--fig-accent, #1f5fa8)" {ring} />'
        if group == "Nc":
            return (f'<polygon points="{x:.1f},{y - 6:.1f} {x + 5.5:.1f},{y + 4:.1f} {x - 5.5:.1f},{y + 4:.1f}" '
                    f'fill="var(--fig-warn, #c2521f)" {ring} />')
        return (f'<rect x="{x - 4:.1f}" y="{y - 4:.1f}" width="8" height="8" fill="var(--fig-bg, #ffffff)" '
                f'stroke="{ink_soft}" stroke-width="1.5" />')

    out = _open(_WIDTH, top + side + 58) + (
        _text(20, 22, "Most pairs of sensors correlate as strongly as their scatter allows", size=13,
              anchor="start", weight="600")
        + _text(20, 40, "each mark is one of the 91 pairs of sensors", size=11, anchor="start",
                fill=ink_soft)
        + f'<rect x="{left}" y="{top}" width="{side}" height="{side}" fill="var(--fig-bg, #ffffff)" '
        f'stroke="var(--line, #dfe3e9)" stroke-width="1" />'
    )
    for value in (0.25, 0.5, 0.75):
        out += (
            f'<line x1="{to_x(value):.1f}" y1="{top}" x2="{to_x(value):.1f}" y2="{top + side}" '
            f'stroke="var(--line, #dfe3e9)" stroke-width="1" />'
            f'<line x1="{left}" y1="{to_y(value):.1f}" x2="{left + side}" y2="{to_y(value):.1f}" '
            f'stroke="var(--line, #dfe3e9)" stroke-width="1" />'
        )
    for value in (0.0, 0.25, 0.5, 0.75, 1.0):
        out += (
            _mono(to_x(value), top + side + 16, f"{value:g}", size=10, fill=ink_soft)
            + _mono(left - 8, to_y(value) + 3.5, f"{value:g}", size=10, anchor="end", fill=ink_soft)
        )
    out += (
        f'<line x1="{to_x(0):.1f}" y1="{to_y(0):.1f}" x2="{to_x(1):.1f}" y2="{to_y(1):.1f}" '
        f'stroke="{ink}" stroke-width="1.25" stroke-dasharray="5 4" />'
        + _text(to_x(0.5), top + side + 38, "noise limit: the largest correlation the pair's scatter allows",
                size=12, fill=ink_soft)
        + f'<g transform="translate({left - 46},{top + side / 2}) rotate(-90)">'
        + _text(0, 0, "size of the correlation measured", size=12, fill=ink_soft)
        + "</g>"
        + f'<g transform="translate({to_x(0.27):.1f},{to_y(0.30):.1f}) rotate(-45)">'
        + _text(0, 0, "measured = limit", size=11, fill=ink_soft)
        + "</g>"
        + _text(to_x(0.03), to_y(0.945), "above the line: more than", size=11, anchor="start",
                fill=ink_soft)
        + _text(to_x(0.03), to_y(0.905), "the scatter allows", size=11, anchor="start",
                fill=ink_soft)
        + _text(to_x(0.97), to_y(0.445), "below the line: the slow drifts", size=11, anchor="end",
                fill=ink_soft)
        + _text(to_x(0.97), to_y(0.405), "of the two do not move in step", size=11, anchor="end",
                fill=ink_soft)
    )
    for group in ("P15", "Nc", "other"):
        chosen = table[table["group"] == group]
        for pair, value, limit in zip(chosen["pair"], chosen["correlation"], chosen["noise limit"],
                                      strict=True):
            x, y = to_x(limit), to_y(abs(value))
            out += (
                f"<g><title>{html.escape(pair)}: correlation {value:.3f}, noise limit {limit:.3f}</title>"
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="11" fill="transparent" />{mark(x, y, group)}</g>'
            )

    # The names of the three groups stand beside their marks, and the pair
    # the page has followed so far is ringed.
    counts = table["group"].value_counts()
    first, second = _EXAMPLE_PAIR
    example = table.set_index("pair").loc[f"{first} and {second}"]
    ex, ey = to_x(example["noise limit"]), to_y(abs(example["correlation"]))
    out += (
        _text(to_x(0.60), to_y(0.775), f"{counts['other']} pairs along the line", size=11, anchor="end")
        + _text(to_x(0.71), to_y(0.215), f"{counts['Nc']} pairs with Nc", size=11, anchor="end")
        + _text(to_x(0.30), to_y(0.125), f"{counts['P15']} pairs with P15", size=11, anchor="start")
        + f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="8.5" fill="none" stroke="{ink}" stroke-width="1.5" />'
        f'<line x1="{ex - 6.5:.1f}" y1="{ey - 6.5:.1f}" x2="{to_x(0.795):.1f}" y2="{to_y(0.868):.1f}" '
        f'stroke="{ink}" stroke-width="1" />'
        + _text(to_x(0.79), to_y(0.875), f"{first} and {second}", size=11, anchor="end")
    )

    # The key says in words what each group of marks is.
    ratio = table["size ÷ limit"]
    plain = ratio[table["group"] == "other"]
    key_x, y = left + side + 44, top + 14
    rises, falls = int(directions.loc["Nc", "engines where it rises"]), int(directions.loc["Nc", "engines where it falls"])
    entries = (
        ("other", f"{counts['other']} pairs of the twelve sensors that drift in step",
         (f"Each correlates at {plain.min():.2f} to {plain.max():.2f} of its limit:",
          "how strong the pair looks is set by its scatter.")),
        ("Nc", f"{counts['Nc']} pairs with Nc",
         (f"Far below their limits: Nc rises on {rises} engines",
          f"and falls on {falls}, so its drift is out of step.")),
        ("P15", f"{counts['P15']} pairs with P15",
         ("P15 is recorded at two values only, so the",
          "split into drift and scatter does not fit it.")),
    )
    for group, name, lines in entries:
        out += mark(key_x, y - 4, group) + _text(key_x + 14, y, name, size=12, anchor="start", weight="600")
        for k, words in enumerate(lines):
            out += _text(key_x + 14, y + 17 + 15 * k, words, size=11, anchor="start", fill=ink_soft)
        y += 66
    limit_text = (
        f"\u221a({shares[first]:.2f} \u00d7 {shares[second]:.2f}) = {example['noise limit']:.2f}"
    )
    out += (
        f'<line x1="{key_x - 8}" y1="{y - 4}" x2="{key_x + 8}" y2="{y - 4}" stroke="{ink}" '
        f'stroke-width="1.25" stroke-dasharray="5 4" />'
        + _text(key_x + 14, y, "The noise limit", size=12, anchor="start", weight="600")
        + _text(key_x + 14, y + 17, "The correlation a pair would show if its two", size=11,
                anchor="start", fill=ink_soft)
        + _text(key_x + 14, y + 32, "slow drifts moved in perfect step.", size=11, anchor="start",
                fill=ink_soft)
        + f'<circle cx="{key_x}" cy="{y + 62}" r="8.5" fill="none" stroke="{ink}" stroke-width="1.5" />'
        + mark(key_x, y + 62, "other")
        + _text(key_x + 14, y + 66, f"Example: {first} and {second}", size=12, anchor="start", weight="600")
        + _text(key_x + 14, y + 83,
                f"Drift shares {shares[first]:.2f} and {shares[second]:.2f}, so the limit is",
                size=11, anchor="start", fill=ink_soft)
        + _text(key_x + 14, y + 98,
                f"{limit_text}. Measured: {abs(example['correlation']):.2f}.",
                size=11, anchor="start", fill=ink_soft)
    )
    return out + "</svg>"


# --------------------------------------------------------------------------
# Every figure by name, and drawing one for a page or a notebook
# --------------------------------------------------------------------------


def draw_engine_ncmapss() -> str:
    """N-CMAPSS's 18 inputs as two lists, the drawing to show where the page has no script.

    With its script, the page draws them on the engine instead (assets/engine-view.js).
    The lists are read from data/sensors/, so they cannot drift from what the network takes.
    """
    rows = [("Measured sensors, Table 5", NCMAPSS_MEASUREMENTS),
            ("Flight conditions, Table 4", NCMAPSS_FLIGHT_CONDITIONS)]
    height = 60 + 22 * (len(NCMAPSS_MEASUREMENTS) + len(NCMAPSS_FLIGHT_CONDITIONS)) + 40 * len(rows)
    parts, y = [], 40.0
    for title, signals in rows:
        parts.append(_text(40, y, title, size=14, anchor="start", weight="600"))
        y += 26
        for signal in signals:
            parts.append(_mono(60, y, signal.symbol, size=13, anchor="start", weight="600"))
            parts.append(_text(140, y, f"{signal.description} ({signal.unit})", size=13, anchor="start"))
            y += 22
        y += 14
    return _open(_WIDTH, height) + "".join(parts) + "</svg>"


FIGURES: tuple[Figure, ...] = (
    Figure("engine", draw_engine),
    Figure("engine-ncmapss", draw_engine_ncmapss),
    Figure("rul-curve", draw_rul_curve, needs_data=True),
    Figure("worked-example", draw_worked_example, needs_data=True, needs_torch=True),
    Figure("sensor-selection", draw_sensor_selection),
    Figure("correlation", draw_correlation, needs_data=True),
    Figure("smoothing", draw_smoothing, needs_data=True),
    Figure("windowing", draw_windowing, needs_data=True),
    Figure("pipeline", draw_pipeline),
    Figure("notebook-map", draw_notebook_map, needs_data=True),
    Figure("adjacency", draw_adjacency_matrix),
    Figure("message-passing", draw_message_passing),
    Figure("reach", draw_reach),
    Figure("architecture", draw_architecture, needs_torch=True),
    Figure("architecture-overview", draw_architecture_overview, needs_torch=True),
    Figure("lstm-cell", draw_lstm_cell),
    Figure("shapley", draw_shapley),
    Figure("lifetimes", draw_lifetimes, needs_data=True),
    Figure("sensor-trends", draw_sensor_trends, needs_data=True),
    Figure("sensor-correlations", draw_sensor_correlations, needs_data=True),
    Figure("sensor-changes", draw_sensor_changes, needs_data=True),
    Figure("drift-shares", draw_drift_shares, needs_data=True),
    Figure("noise-limit", draw_noise_limit, needs_data=True),
)

_BY_NAME = {figure.name: figure for figure in FIGURES}


def figure_names() -> tuple[str, ...]:
    """Every figure this website can draw, in the order they are introduced."""
    return tuple(figure.name for figure in FIGURES)


def _notice(kind: str, title: str, body: str) -> str:
    """A block explaining why a figure could not be drawn, instead of a figure."""
    return (
        f'<div class="figure-notice figure-notice--{kind}">'
        f"<strong>{html.escape(title)}</strong><p>{html.escape(body)}</p></div>"
    )


def _torch_is_missing(error: ImportError) -> bool:
    """Whether the import that failed was of PyTorch or one of its parts."""
    name = error.name or ""
    return name == "torch" or name.startswith("torch.")


def _failed(error: Exception) -> str:
    """The notice for a figure that broke, naming the error rather than guessing a cause."""
    return _notice(
        "error",
        "This figure could not be drawn",
        f"{error.__class__.__name__}: {error}",
    )


def render_figure(name: str) -> str:
    """Draw one figure by name, or explain why it cannot be drawn."""
    figure = _BY_NAME.get(name)
    if figure is None:
        return _notice(
            "error",
            "No such figure",
            f"{name!r} is not one of: {', '.join(figure_names())}.",
        )
    try:
        return figure.draw()
    except DataMissing as missing:
        return _notice("data", "The NASA files are needed for this figure", str(missing))
    except ImportError as error:
        # PyTorch is the only optional library a figure imports, so a failed
        # import of PyTorch gets the notice saying what to install. The check
        # reads only the name of the module that failed, so an installed
        # PyTorch asked for a name it does not have gets that notice too. Any
        # other failed import, such as a module of this repository renamed
        # without the figure that imports it, is shown as the error it is.
        if not _torch_is_missing(error):
            return _failed(error)
        return _notice(
            "torch",
            "PyTorch is needed for this figure",
            "This figure builds or loads the project's network, which is "
            "written with PyTorch, and reads real numbers off it. Install it "
            "with 'pip install torch' and reload this page.",
        )
    except Exception as error:  # pragma: no cover - defensive
        return _failed(error)
