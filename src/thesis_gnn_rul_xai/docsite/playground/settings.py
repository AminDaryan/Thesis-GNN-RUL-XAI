"""Every setting the playground offers, where each default comes from, and how a request is checked."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from ...data.datasets import (
    BATTERY,
    CMAPSS,
    DATASETS,
    NCMAPSS,
    dataset_of_subset,
    dataset_spec,
)
from ...evaluation.published import TRAINING_SETTINGS, published_row
from ...graph.relations import rgcn_refusal

# Fewer seeds than this is marked as exploratory everywhere it appears.
# CLAUDE.md rule 3: one seed is not a result, and five is the floor.
RESULT_SEEDS = 5


class SettingsError(ValueError):
    """A setting the playground refuses, with the reason in words."""


def _source(kind: str, ref: str, text: str) -> dict[str, str]:
    """Where a setting's default comes from: the paper, a logged choice, or neither."""
    return {"kind": kind, "ref": ref, "text": text}


def _paper(ref: str, text: str) -> dict[str, str]:
    return _source("paper", ref, text)


def _choice(ref: str, text: str) -> dict[str, str]:
    return _source("assumption", ref, text)


def _project(text: str) -> dict[str, str]:
    return _source("project", "", text)


def _extension(text: str) -> dict[str, str]:
    return _source("extension", "", text)


# Every setting the page offers, in the order the form draws them. The groups
# follow the pipeline. Inside a group, the lists of options about what the
# group is for come first: the temporal stage, the sensor graph and its
# rescaling. The small settings are kept together so that they fill rows of
# cells, and a list about something else, the sensor scaling or the learning
# rate's course, follows them on a row of its own. That is not the order the
# preprocessing runs in, which data/pipeline/__init__.py sets; the page groups the settings
# by the steps they decide (SECTIONS in assets/playground.js). Each fact about where a default comes
# from is said once: on the setting when every option shares it, on each
# option when the options differ, and nowhere when nothing sets it.
# An empty text leaves the tag alone, where the value in the control says it.
FIELDS: tuple[dict[str, Any], ...] = (
    # -- data: the form's first tab --------------------------------------
    # The dataset decides which sub-datasets, sensor graphs and sensor
    # scalings the form offers; data/datasets/ holds those lists, and the page
    # receives them as "datasets" (commands.options).
    {"key": "dataset", "group": "data", "label": "Dataset", "kind": "choice",
     "default": CMAPSS.key,
     "choices": [
         {"value": CMAPSS.key, "label": "C-MAPSS (2008)",
          "about": ("NASA's first simulated turbofan fleet: one reading per flight cycle, 21 sensors, three "
                    "operating settings. The network takes the paper's 14 sensors and its physics graph."),
          "source": _paper("Table 5", "")},
         {"value": NCMAPSS.key, "label": "N-CMAPSS (2021)",
          "about": ("NASA's second simulated fleet: whole flights recorded under real flight conditions, with the "
                    "simulated wear of each engine module saved beside the readings. The network takes its 14 "
                    "measured sensors and 4 flight conditions, averaged to one row per flight; the wear values "
                    "are kept aside to check explanations against."),
          "source": _project("assumptions A-47 to A-49 say how this project reads it")},
         {"value": BATTERY.key, "label": "Battery cells (2021)",
          "about": ("Simulated lithium-ion cells (Dubarry and Beck, 2021), aged until they have lost 20% of their "
                    "capacity. The network takes the three losses that cost the capacity, at a check-up every 200 "
                    "cycles: lithium (LLI), positive electrode (LAMPE) and negative electrode (LAMNE). Which loss "
                    "really ended each cell's life is kept aside, so explanations can be checked against it."),
          "source": _project("assumptions A-55 and A-57 to A-60 say how this project reads it and tests explanations on it")},
     ],
     "about": ("Chooses which simulated dataset the pipeline reads: NASA's two engine datasets or the battery "
               "cells. Every later step adapts to it: the sub-datasets, the signals that become graph nodes, "
               "the graphs and scalings that can be used, and how the test set is scored."),
     "source": None},
    {"key": "subset", "group": "data", "label": "Sub-dataset", "kind": "choice",
     "default": "FD001",
     "choices": [{"value": s, "label": s, "source": None, "dataset": spec.key}
                 for spec in DATASETS.values() for s in spec.subsets],
     "about": ("Selects one of NASA's four datasets of simulated engine wear. Each contains separate engines "
               "for training, where the model learns from examples, and testing, where its predictions are "
               "scored. The datasets differ in operating conditions, such as altitude and speed, and in the "
               "types of component deterioration included."),
     "source": _paper("Table 5", "")},
    # -- procedure: set by the choice of procedure at the top of Training ---
    {"key": "validation_fraction", "group": "procedure",
     "label": "Training engines held back",
     "kind": "float", "default": 0.2, "min": 0.0, "max": 0.5, "step": 0.05,
     "about": ("The share of training-file engines reserved for checking progress: 0.2 means 20%. Their "
               "readings do not enter the updates that adjust the model's learned numbers. Their prediction "
               "error selects which training pass to keep. These validation engines are separate from the "
               "test engines used for the final score."),
     "source": _choice("A-06", "")},
    {"key": "early_stopping", "group": "procedure", "label": "Stop when held-back error stalls",
     "kind": "bool", "default": True,
     "about": ("Stops training after the allowed number of passes without a sufficient reduction in "
               "prediction error on the held-back engines. The model from the best recorded pass is restored. "
               "This requires held-back engines; the training procedure turns it on or off."),
     "source": _choice("A-18", "")},
    {"key": "early_stopping_patience", "group": "procedure",
     "label": "Passes allowed without improvement", "kind": "int",
     "default": 20, "min": 1, "max": 1000,
     "about": ("How many consecutive passes without a sufficient improvement on the held-back engines are "
               "allowed before stopping. A larger value waits longer for improvement. Very small reductions "
               "in error do not reset the count. The 'Drop when held-back error stalls' learning-rate option "
               "uses half this value, rounded down, as its waiting period, with a minimum of one pass."),
     "source": _choice("A-18", "")},
    # -- preprocessing -----------------------------------------------------
    {"key": "window_size", "group": "preprocessing", "label": "Window length (cycles)",
     "kind": "int", "default": 30, "min": 1, "max": 100,
     "about": ("A window is one model input: a sensor history spanning this many consecutive flight cycles. "
               "Its training target is the remaining life at the last cycle, after applying the label ceiling. Longer "
               "windows contain more history, but the temporal stage decides how much is used. Engines with "
               "fewer recorded cycles than this are excluded."),
     "source": _paper("Table 6", "")},
    {"key": "window_stride", "group": "preprocessing", "label": "Cycles between windows",
     "kind": "int", "default": 1, "min": 1, "max": 30,
     "about": ("The gap between the start cycles of consecutive windows from the same training or held-back "
               "engine. At 1, a window moves forward by one cycle at a time. Larger gaps generally produce "
               "fewer examples and less overlap. Test engines use only their final complete window, regardless "
               "of this setting."),
     "source": _choice("A-05", "")},
    {"key": "rul_max", "group": "preprocessing", "label": "Label ceiling (cycles)",
     "kind": "int", "default": 125, "min": 10, "max": 3000,
     "about": ("The largest remaining-life target used for training. Any longer remaining life is replaced "
               "by this ceiling, so the model is not asked to distinguish among those longer lifetimes. The "
               "model's output is also limited to this ceiling. This is a labeling choice, not a measurement "
               "of when an engine starts to deteriorate."),
     "source": _choice("A-01", "the chosen value and its evidence are documented in the assumptions log")},
    {"key": "clip_test_labels", "group": "preprocessing", "label": "Cap the test labels too",
     "kind": "bool", "default": True,
     "about": ("Replaces test targets above the label ceiling with the ceiling before scoring. Predictions "
               "are unchanged. With this off, the model is scored against the full remaining life, including "
               "values its output cannot reach. The two choices answer different evaluation questions, so "
               "every reported result must identify which was used."),
     "source": _choice("A-02", "changes the test targets used for scoring")},
    {"key": "smoothing", "group": "preprocessing", "label": "Smooth each sensor",
     "kind": "bool", "default": True,
     "about": ("Replaces each sensor reading with a weighted average of itself and the previous smoothed "
               "reading. The first reading is kept unchanged. Each engine is processed separately, using "
               "the current and earlier cycles only. This reduces rapid fluctuations but can also delay "
               "genuine changes. Turning it off leaves readings unchanged at this step."),
     "source": _paper("Section 3.2.3", "exponential smoothing before windowing")},
    {"key": "smoothing_alpha", "group": "preprocessing", "label": "Smoothing weight on the newest reading",
     "kind": "float", "default": 0.5, "min": 0.05, "max": 1.0, "step": 0.05,
     "about": ("After the first cycle, this fraction of the current reading is combined with the remaining "
               "fraction of the previous smoothed value. At 0.5 they contribute equally. At 1, smoothing "
               "changes nothing. Smaller values give older readings more influence and respond more slowly "
               "to a sustained change. Used only when smoothing is on."),
     "source": _choice("A-04", "")},
    {"key": "normalization", "group": "preprocessing", "label": "Sensor scaling",
     "kind": "choice", "default": "zscore",
     "choices": [
         {"value": "zscore", "label": "Mean and spread of the training engines", "source": None},
         {"value": "minmax_per_condition", "label": "Training range 0 to 1, per operating condition",
          "source": None},
         {"value": "minmax_global", "label": "Training range 0 to 1, all training rows", "source": None},
     ],
     "about": ("Rescales each sensor using training engines only; the same rule then handles held-back and "
               "test engines."
               "\nMean and spread: subtract the training mean and divide by the standard deviation, a measure "
               "of spread around that mean."
               "\nTraining range: map the training minimum to 0 and maximum to 1, either separately for groups "
               "of similar operating settings or across all training rows. New readings can fall outside 0 "
               "to 1. Sensors with effectively no training variation become 0."),
     "source": _choice("A-03", "the scaling method is a documented project choice")},
    # -- temporal stage ----------------------------------------------------
    {"key": "temporal", "group": "temporal", "label": "Temporal stage", "kind": "choice",
     "default": "lstm",
     "choices": [
         {"value": "lstm", "label": "LSTM, one per sensor",
          "about": ("A long short-term memory network (LSTM) reads each sensor's window from oldest to newest. "
                    "It combines each reading with a numerical memory of earlier readings, using rules adjusted "
                    "during training. Its final output is converted into the numbers passed to the graph. "
                    "Memory starts afresh for each window."),
          "source": _paper("Section 2.2", "")},
         {"value": "last_cycle", "label": "w/o LSTM: keep only the last cycle",
          "about": ("Passes each sensor's final preprocessed reading to the graph, with no learned operation "
                    "in this step. Earlier entries in the window are discarded here, although smoothing may "
                    "already have mixed earlier readings into the final value. 'w/o LSTM' means without the "
                    "network that processes the readings in time order."),
          "source": _choice("A-07", "")},
         {"value": "gru", "label": "GRU, one per sensor",
          "about": ("A gated recurrent unit (GRU) reads each sensor's window from oldest to newest, combining "
                    "each reading with a numerical memory of earlier readings. It carries one memory vector, "
                    "a list of numbers, between cycles; the LSTM carries two. Memory starts afresh for each "
                    "window. This is an alternative model added by this project."),
          "source": _source("extension", "A-36", "an alternative to the paper's LSTM, at the LSTM stage's size")},
         {"value": "tcn", "label": "TCN, one per sensor",
          "about": ("A temporal convolutional network (TCN) reads each sensor's window with filters, short "
                    "lists of learned multipliers. At each cycle a filter multiplies the values at that cycle and "
                    "one earlier cycle, adds the products and an offset, and never uses a later cycle; later "
                    "filters read earlier filters' results. Four blocks of two filters, spaced 1, 2, 4 and 8 "
                    "cycles apart, let the last cycle's result reach 30 cycles back, so a window longer than 31 "
                    "cycles is not read in full. It carries no memory between cycles. This is an alternative "
                    "model added by this project."),
          "source": _source("extension", "A-43", "an alternative to the paper's LSTM; its width is the hidden "
                            "size, its filter length and number of blocks are fixed at 2 and 4")},
         {"value": "mean_window", "label": "Average over the window",
          "about": ("Passes the ordinary average of each sensor's preprocessed readings in the window to the "
                    "graph: add them and divide by the window length. Each sensor contributes one number. "
                    "This step has no learned numbers and does not preserve the order of readings within "
                    "the window."),
          "source": _extension("no learned parameters")},
         {"value": "window_summary", "label": "Last reading, average and change over the window",
          "about": ("Passes three numbers per sensor: the final preprocessed reading, the window average, and "
                    "the change from start to end of a fitted straight line. The line minimizes the sum of "
                    "squared differences from the readings. This step has no learned numbers and requires "
                    "at least two cycles; the graph layers learn how to combine its outputs."),
          "source": _extension("three summaries per sensor (assumption A-28)")},
         {"value": "raw_window", "label": "The whole window straight into the graph layer",
          "about": ("Passes every preprocessed reading in the window to the graph, in time order. Each sensor "
                    "therefore contributes as many numbers as there are cycles in the window. This step has "
                    "no learned numbers; the first graph layer then learns weighted sums across those cycle "
                    "positions, using the same multipliers for every sensor."),
          "source": _extension("the arrangement the last-cycle stage replaced")},
     ],
     "about": ("Decides how to represent each sensor's history before sensors exchange information. It takes "
               "that sensor's window of preprocessed readings and produces one or more numbers for the graph "
               "layers. The options either compute fixed summaries, pass all readings through, or learn how "
               "to combine readings in time order."),
     "source": None},
    {"key": "temporal_hidden", "group": "temporal", "label": "Hidden size", "kind": "int",
     "default": 32, "min": 1, "max": 512,
     "about": ("The length of each memory vector, a list of numbers carried between cycles by the selected "
               "temporal network. A GRU carries one such list; an LSTM carries two. A TCN carries none: for it "
               "this is the width, how many values each of its filter layers computes at every cycle. A larger "
               "value adds learned numbers to the model. It does not change the window length or directly set "
               "how many numbers reach the graph."),
     "source": _choice("A-26", "")},
    {"key": "temporal_out_features", "group": "temporal",
     "label": "Numbers handed to the graph per sensor", "kind": "int",
     "default": 1, "min": 1, "max": 64,
     "about": ("How many numbers each sensor passes from its LSTM, GRU or TCN to the graph layers. Each is a "
               "weighted sum of that sensor's final temporal output, plus an added constant. The multipliers "
               "and constants are learned during training and shared across sensors. This setting does not "
               "change the number of sensors."),
     "source": _choice("A-26", "Table 4 gives one number per sensor; the conversion to it is our choice")},
    {"key": "shared_across_sensors", "group": "temporal",
     "label": "One network shared by all sensors", "kind": "bool", "default": False,
     "about": ("Off: each sensor has its own temporal network with its own learned numbers. On: the same "
               "network processes every sensor's window separately, without a sensor identifier. Sharing "
               "reduces the number of learned numbers; it does not mix readings from different sensors. "
               "Each window still starts with a fresh memory, in the networks that carry one."),
     "source": _extension("")},
    # -- graph layers: whether there are any, the graph they run on, then
    # their sizes. The sensor graph is built while the data is prepared, but it
    # is drawn with the layers that use it, where the page's pipeline shows it too.
    {"key": "spatial", "group": "graph", "label": "Graph layers in the network", "kind": "choice",
     "default": "gcn",
     "choices": [
         {"value": "gcn", "label": "Three graph layers",
          "about": ("Each sensor's numbers from the temporal stage pass through three graph layers, in which "
                    "every sensor combines its own numbers with those of the sensors it is connected to. Only "
                    "then are all sensors' numbers laid end to end for the fully connected layers."),
          "source": _paper("Table 4", "")},
         {"value": "none", "label": "w/o GCN: no graph layers",
          "about": ("Leaves the graph layers out. Each sensor's numbers from the temporal stage are laid end "
                    "to end in one row and go straight into the first fully connected layer, so no sensor "
                    "receives anything from a connected sensor and the sensor graph is not used at all. "
                    "'w/o GCN' means without the graph convolutional network, the paper's name for the graph "
                    "layers."),
          "source": _choice("A-42", "the paper reports this model but never says what replaced the graph "
                                    "layers")},
         # ASSUMPTION A-46: the paper's 41 connections, each labelled with the
         # construction step that joins it, and one set of multipliers per label.
         # ASSUMPTION A-51: on the zhou graph, each connection labelled with the
         # physical process of Zhou et al. (2027, Table 2) whose rule joins it.
         {"value": "rgcn", "label": "Three graph layers with labelled connections (R-GCN)",
          "about": ("Keeps the three graph layers and labels each connection with why its two sensors are "
                    "joined. On the paper's physics graph: the construction step that joins them, same engine "
                    "station, speed correction, thermodynamic process, combustion and control, or cooling; 17 "
                    "labels follow the paper's examples, 24 are our reading. On Zhou et al.'s graph: the "
                    "physical process whose rule joins them, operating condition, mechanical transmission, "
                    "temperature evolution, pressure evolution or bleed air. Each label, and each sensor's tie "
                    "to itself, gets its own learned multipliers. Runs on these two graphs only. 'R-GCN' means "
                    "relational graph convolutional network."),
          "source": _choice("A-46", "the paper's connections carry no labels; the labels and this layer are "
                                    "our extension, on Zhou et al.'s graph as well (A-51)")},
     ],
     "about": ("Decides whether the network has graph layers, and whether their connections carry labels. With "
               "graph layers, sensors exchange numbers along the connections of the sensor graph; with labelled "
               "connections, each kind of connection has its own learned multipliers. Without graph layers, the "
               "fully connected layers are the only place where different sensors' numbers meet."),
     "source": None},
    {"key": "graph", "group": "graph", "label": "Sensor graph", "kind": "choice",
     "default": "physics",
     "choices": [
         {"value": "physics", "label": "The paper's physics graph",
          "about": ("Connects the sensor pairs that the paper lists as related. The authors motivate "
                    "these connections using sensor locations and engine relationships. The connections "
                    "control which sensors exchange numbers in this model and remain fixed during training. "
                    "A connection does not by itself establish a causal relationship."),
          "source": _paper("Table 3", "")},
         {"value": "complete", "label": "Every sensor joined to every other",
          "about": ("Connects every sensor to every other. With either graph-rescaling option, each sensor "
                    "then receives the same average of all sensors' incoming numbers. The first graph layer "
                    "therefore produces identical representations for every sensor. This changes both the "
                    "connections and the averaging, so it cannot isolate the value of physical knowledge."),
          "source": _choice("A-19", "our interpretation of the paper's variant without a physics prior")},
         {"value": "correlation", "label": "The 41 most correlated sensor pairs",
          "about": ("Connects the 41 pairs with the strongest positive or negative linear association, "
                    "measured on preprocessed training readings using Pearson correlation, a score from -1 "
                    "to 1 for how closely two readings follow a straight line. A strong association "
                    "does not prove causation. "
                    "The graph has the same pair count as the paper's graph and stays fixed during training."),
          "source": _choice("A-27", "built from each seed's own training engines, so seeds "
                                    "can get slightly different graphs")},
         # ASSUMPTION A-45 and A-50: Zhou et al. (2027)'s rules drawn on each
         # dataset's own inputs; the one physics graph N-CMAPSS can take.
         {"value": "zhou", "label": "Zhou et al.'s physics rules",
          "about": ("Connects the sensors by another study's rules (Zhou et al., 2027), which join engine "
                    "variables through five physical processes: the operating condition, the two shafts, the "
                    "temperatures and the pressures along the gas path, and the bleed air. The same rules serve "
                    "both datasets, each with its own inputs, so this is the physics graph N-CMAPSS can use; the "
                    "paper's graph covers C-MAPSS sensors only. On C-MAPSS it joins 50 pairs, 26 of them also "
                    "in the paper's graph; on N-CMAPSS, 102 pairs of the 18 inputs."),
          "source": _choice("A-50", "Zhou et al. print rules, not a matrix; drawing them on these inputs, and "
                                    "reading their shaft-speed rule, is ours (A-45 for C-MAPSS)")},
         {"value": "plating", "label": "Lithium plating",
          "about": ("For the battery cells. Joins the negative electrode's loss to the other two losses, as the "
                    "simulation's plating equations do: lithium plates onto a negative electrode that has become "
                    "too small and is lost, and the positive electrode's loss moves the point where that starts. "
                    "Lithium and the positive electrode do not act on each other there, so they are not joined."),
          "source": _choice("A-60", "the source gives equations, not a graph; reading two connections from them "
                                    "is ours")},
         {"value": "voltage", "label": "Neighbouring voltage ranges",
          "about": ("The battery cells' first design, kept for its stored runs. Joins each of the 14 voltage ranges to the next one up and the next "
                    "one down, 13 connections in a chain. When ageing shifts a cell's charge curve, charge can "
                    "leave a range only across a border it shares with a neighbour. This describes the curve, "
                    "not a mechanism, and it says nothing about which loss moves which range."),
          "source": _choice("A-56", "no published graph exists for these inputs")},
     ],
     "about": ("A graph is a set of sensors and connections between them. Each graph layer combines a "
               "sensor's current numbers with those of its connected neighbours. The connections and mixing "
               "weights from graph rescaling are fixed before model training; the later multipliers are learned. "
               "Each layer can "
               "carry information across one further connection."),
     "source": None},
    {"key": "adjacency_normalization", "group": "graph",
     "label": "Graph rescaling", "kind": "choice", "default": "row",
     "choices": [
         {"value": "row", "label": "Each row sums to one", "source": None},
         {"value": "symmetric", "label": "Symmetric, by both degrees", "source": None},
     ],
     "about": ("First include each sensor's own numbers alongside its neighbours'. Then assign weights to "
               "these connections using their counts, including the connection to itself."
               "\nEach row sums to one: take the ordinary average of the sensor and its neighbours."
               "\nSymmetric, by both degrees: divide each connection's weight by the square root of the two "
               "sensors' connection counts multiplied together. This reduces weights involving many "
               "connections; it need not produce an average."),
     "source": _choice("A-21", "the paper describes the step but prints no formula")},
    {"key": "gcn_hidden", "group": "graph", "label": "Graph layer widths", "kind": "widths",
     "default": [32, 64, 32], "min": 1, "max": 512, "length": 3,
     "about": ("How many numbers each sensor has after each of the three graph layers. A layer taking in 32 "
               "numbers per sensor and giving out 64 learns a table of 32 times 64 multipliers, used for every "
               "sensor, plus an optional offset for each output. A wider layer has more to learn. The last width, times the 14 "
               "sensors, is how many numbers reach the first fully connected layer."),
     "source": _paper("Table 4", "")},
    {"key": "fc_hidden", "group": "graph", "label": "First fully connected width",
     "kind": "int", "default": 128, "min": 1, "max": 2048,
     "about": ("Every sensor's numbers from the graph layers are laid end to end in one row, and this layer "
               "turns that row into as many new numbers as set here. Each is made by multiplying the whole row "
               "by learned numbers and adding up the results plus a learned offset, with a negative total set to "
               "zero, so any sensor can affect any of them."),
     "source": _paper("Table 4", "")},
    {"key": "gcn_bias", "group": "graph", "label": "Bias in the graph layers",
     "kind": "bool", "default": False,
     "about": ("With this on, each graph layer adds a learned offset to every number it gives out, the same "
               "offsets for every sensor, before negative results are set to zero. With it off, a layer only "
               "multiplies and adds up what came in, so if everything coming in is zero, everything going out is "
               "zero too."),
     "source": _choice("A-12", "Table 4 lists only a weight matrix per layer")},
    # -- training ----------------------------------------------------------
    {"key": "epochs", "group": "training", "label": "Passes over the training data",
     "kind": "int", "default": TRAINING_SETTINGS["epochs"], "min": 1, "max": 1000,
     "about": ("How many times training goes through all the training windows, in a new shuffled order each "
               "time, correcting the network's learned numbers after every group of windows. More passes give "
               "more chances to improve but take longer. When engines are held back, training can stop before "
               "the last pass."),
     "source": _paper("Table 6", "")},
    {"key": "batch_size", "group": "training", "label": "Windows per update",
     "kind": "int", "default": TRAINING_SETTINGS["batch_size"], "min": 1, "max": 4096,
     "about": ("Each pass splits the shuffled training windows into groups of this many. After each group the "
               "network corrects its learned numbers once, based on how far its predictions for that group were "
               "from the remaining life each window is labelled with. Smaller groups mean more corrections per "
               "pass, each based on fewer windows."),
     "source": _paper("Table 6", "")},
    {"key": "learning_rate", "group": "training", "label": "First learning rate",
     "kind": "float", "default": TRAINING_SETTINGS["learning_rate"],
     "min": 1e-4, "max": 1.0, "step": 1e-4,
     "about": ("Scales the updates to the model's learned numbers at the start of training. Adam, the training "
               "algorithm, measures how prediction error changes with each learned number and uses the history "
               "of those measurements to decide each update. "
               "A larger rate allows larger steps, which can speed learning or make it unstable. A smaller "
               "rate can slow progress. Neither guarantees a better result."),
     "source": _paper("Table 6", "")},
    {"key": "final_learning_rate", "group": "training", "label": "Last learning rate",
     "kind": "float", "default": TRAINING_SETTINGS["final_learning_rate"],
     "min": 1e-5, "max": 1.0, "step": 1e-5,
     "about": ("The intended final scale for updates to the model's learned numbers. The schedule determines "
               "how the rate approaches it; stopping early may prevent it being reached. For the option that "
               "waits for stalled error, this is a lower limit. 'Never changes' ignores it. It cannot exceed "
               "the first rate, and a smaller rate does not guarantee smaller actual updates."),
     "source": _paper("Table 6", "")},
    {"key": "lr_schedule", "group": "training", "label": "How the rate gets there",
     "kind": "choice", "default": "step",
     "choices": [
         {"value": v, "label": label, "source": None}
         for v, label in (
             ("step", "One drop, halfway"),
             ("exponential", "The same factor every pass"),
             ("cosine", "A half cosine"),
             ("plateau", "Drop when held-back error stalls"),
             ("constant", "Never changes"),
         )
     ],
     "about": ("Controls how the update scale changes between passes."
               "\nOne drop, halfway: switch from first to last rate halfway through."
               "\nThe same factor every pass: multiply by a fixed factor, reaching the last rate."
               "\nA half cosine: decrease smoothly, slowest near both ends."
               "\nDrop when held-back error stalls: cut to one tenth after error stalls, never below the last "
               "rate; requires held-back engines."
               "\nNever changes: retain the first rate."
               "\nOne-pass runs use the first rate. Early stopping can prevent reaching the last rate."),
     "source": _choice("A-17", "")},
    # -- repeats -----------------------------------------------------------
    {"key": "seed", "group": "training", "label": "First seed", "kind": "int",
     "default": 42, "min": 0, "max": 2**31 - 1,
     "about": ("Sets the starting point for random choices: which engines are held back, the model's initial "
               "learned numbers, and the order of training windows. Reusing it helps repeat a run, but does not "
               "guarantee identical results across computers or software versions. Each further repeat uses "
               "the next whole number. The seed is an identifier, not a quality score."),
     "source": None},
    {"key": "seeds", "group": "training", "label": "Number of repeats", "kind": "int",
     "default": RESULT_SEEDS, "min": 1, "max": 20,
     "about": ("Trains a new model with each successive seed, then reports the mean score and standard "
               "deviation, a measure of the scores' spread. This measures variation across these random "
               "choices, not uncertainty for an individual engine's prediction. The project requires at "
               "least five repeats for a reportable result; fewer are exploratory."),
     "source": _project("")},
    {"key": "fixed_split", "group": "training", "label": "Same held-back engines for every seed",
     "kind": "bool", "default": False,
     "about": ("Draws the held-back engines once, with the first seed, and gives every repeat the same ones; "
               "only the learned numbers' starting values and the windows' order still change. The spread "
               "between repeats then leaves out how much the choice of engines moves the result, and the run's "
               "page warns of it. It matters only when engines are held back."),
     "source": _project("excludes variation from changing the held-back engines; report this choice")},
    {"key": "device", "group": "training", "label": "Device", "kind": "choice",
     "default": "auto",
     "choices": [{"value": v, "label": v, "source": None} for v in ("auto", "cpu", "cuda")],
     "about": ("Decides which chip does the network's arithmetic, the computer's main processor or an NVIDIA "
               "graphics card. The settings and the steps of the run stay the same."
               "\nauto: the graphics card when one can be used, otherwise the processor."
               "\ncpu: always the processor."
               "\ncuda: always the graphics card; the run stops with an error if none can be used."),
     "source": None},
)

_BY_KEY = {spec["key"]: spec for spec in FIELDS}

# The steps of the form, the first five of its six tabs, in this order (the page adds the
# sixth, Train model, which holds no setting). The "procedure"
# group is left out on purpose: its settings are drawn at the top of Training,
# under the choice of procedure, which is their only control.
GROUPS = (
    ("data", "Data"),
    ("preprocessing", "Preprocessing"),
    ("temporal", "Temporal stage"),
    ("graph", "Graph layers"),
    ("training", "Training config"),
)

# The four model variants of Table 11, as settings: a stored run is set beside
# the row whose settings it has. Taking the LSTM out of the page's pipeline
# gives "w/o LSTM", taking the physics prior out gives "w/o Physics prior",
# and taking the graph layers out gives "w/o GCN", which names no sensor graph
# because a network without graph layers never uses one.
ABLATIONS = (
    {"key": "full", "settings": {"temporal": "lstm", "graph": "physics", "spatial": "gcn"}},
    {"key": "without_lstm", "settings": {"temporal": "last_cycle", "graph": "physics", "spatial": "gcn"}},
    {"key": "without_physics_prior", "settings": {"temporal": "lstm", "graph": "complete", "spatial": "gcn"}},
    {"key": "without_gcn", "settings": {"temporal": "lstm", "spatial": "none"}},
)

# What the choice of procedure is for, behind the i beside its name.
PROCEDURE_ABOUT = ("Decides whether some training engines are set aside to check the network's progress, "
                   "and so which pass's learned numbers are kept at the end. The engine groups are chosen "
                   "during preprocessing, before calculating rescaling statistics.")

# The two training procedures, and the only control for how many engines are
# held back and whether the best pass's weights are restored. They are one
# choice because it moves what the LSTM is worth (F-16), and the first one in
# the Training group. Neither sets the number of passes, which is the next one.
PROCEDURES = (
    {"key": "paper", "label": "The paper's procedure",
     "about": ("Uses every training-file engine, runs the selected number of complete passes, and keeps the "
               "final learned numbers. No engines are reserved for selecting an earlier pass or stopping "
               "when their prediction error stalls. This follows the paper's stated fixed training length; "
               "the paper does not describe a separate validation group."),
     "source": _paper("Table 6", "fixed training length; other unspecified choices remain documented separately"),
     "settings": {"validation_fraction": 0.0, "early_stopping": False}},
    {"key": "project", "label": "Held back, best pass",
     "about": ("Reserves some training-file engines to check progress after every pass. They do not update "
               "the model's learned numbers. A sufficient reduction in their prediction error saves a new "
               "best version; training stops after too many passes without one and restores that version. "
               "This leaves fewer engines for learning and makes validation part of model selection."),
     "source": _choice("A-06", "validation and early stopping are project choices (assumption A-18); their effect "
                               "on the LSTM comparison is documented separately (finding F-16)."),
     "settings": {"validation_fraction": 0.2, "early_stopping": True}},
)


# The Greek letter gamma, the name the GNN-LRP paper gives the rule's setting,
# made from its code point because ruff reads the letter itself as a Latin y.
_GAMMA = chr(0x03B3)

# What the Explain tab's setting of the walk rule is for, behind the i beside
# its name. Its options come from different places, so, as for the temporal
# stage and the graph in the Design tab, each option carries its own source
# and the row none. Why the first graph layer gets 0 is said here once, not
# again in every option; only the authors' option names that layer, because
# its label would otherwise claim the authors' numbers there too.
GAMMA_ABOUT = ("Decides how a walk explanation divides each graph layer's numbers among the sensors that "
               "sent them. Extra weight for positive contributions shrinks the negative shares, while every "
               "option keeps the same total and leaves the prediction unchanged. Explaining the same windows "
               "under two options shows how far the largest walks depend on this choice. Under every option "
               "the first graph layer gets no extra weight, because its inputs can be negative.")

# The settings of the walk rule a reader may choose, the first the default.
# The value is what scripts/explain.py takes as --gamma, which turns it into
# one number per graph layer, always 0 at the first. The two after the
# baseline are the two that assumption A-29 compares with the authors' when
# it measures how far a ranking of connections moves with gamma.
GAMMA_SETTINGS = (
    {"value": "authors", "label": "The authors' setting",
     "about": ("The default of the method's authors, except that the first graph layer gets no extra weight: "
               "positive contributions get extra weight that falls in equal steps to none at the last graph "
               "layer, so with three graph layers only the middle one is weighted."),
     "source": _choice("A-29", f"{_GAMMA} 0, 1.5 and 0 for three graph layers: the default of the authors' "
                               "published code, 3 falling in equal steps to 0, with its first value replaced")},
    {"value": "gnn-gi", "label": "No extra weight",
     "about": ("Gives positive contributions no extra weight at any graph layer, so each walk's share is its "
               "starting number times the multipliers along it. The method's authors call this their simpler "
               "baseline and report it as noisier."),
     "source": _source("extension", "A-29", f"{_GAMMA} 0 at every graph layer: the baseline the GNN-LRP paper "
                                            "calls GNN-GI")},
    {"value": "falling", "label": "Halving extra weight",
     "about": ("Counts a positive contribution half again as much at the second graph layer, then halves "
               "that extra at each later layer: a quarter more at the third. With three graph layers it "
               "weights the middle one less than the authors' setting and the last one more."),
     "source": _source("extension", "A-29", f"{_GAMMA} 0, 0.5 and 0.25 for three graph layers: the halving "
                                            "the GNN-LRP paper uses for VGG-16 (its Section 5.3), started here "
                                            "at the second graph layer; the numbers for this network are ours, "
                                            "one of the two settings the assumptions log compares with the "
                                            "authors'")},
    {"value": "flat", "label": "Equal extra weight after the first layer",
     "about": ("Counts a positive contribution twice at every graph layer after the first. Unlike the "
               "authors' setting, it also weights the last graph layer."),
     "source": _source("extension", "A-29", f"{_GAMMA} 0, then 1 at every later graph layer: ours, the other "
                                            "setting the assumptions log compares with the authors'")},
)
_GAMMA_LABELS = {setting["value"]: setting["label"] for setting in GAMMA_SETTINGS}


# Where the "Read more" at the foot of an i leads, opened in a new tab: the part
# of the documentation that explains a setting (by its key), an option
# ("key=value") or an option of
# the Explain tab ("explain=value"). A heading is written as the document has
# it; "entry" leads to an entry of the assumptions log instead.
_PIPELINE, _MODEL, _GRAPHS = "docs/learn/04_the_pipeline.md", "docs/learn/05_the_model.md", "docs/learn/02_graphs.md"
_TEMPORAL, _TRAINING = "src/thesis_gnn_rul_xai/models/temporal/README.md", "src/thesis_gnn_rul_xai/training/README.md"
_READ_MORE: dict[str, tuple[str, str]] = {
    "subset": ("docs/learn/01_the_problem.md", "The data: NASA's C-MAPSS engines"),
    "dataset": ("docs/resources/ncmapss.md", "N-CMAPSS and C-MAPSS side by side"),
    "dataset=cmapss": ("docs/resources/cmapss.md", "C-MAPSS dataset (2008)"),
    "dataset=ncmapss": ("docs/resources/ncmapss.md", "N-CMAPSS dataset (2021)"),
    "dataset=battery": ("docs/resources/battery.md", "Battery cell dataset (2021)"),
    "graph=plating": ("src/thesis_gnn_rul_xai/graph/README.md", "The three losses of a battery cell"),
    "graph=voltage": ("src/thesis_gnn_rul_xai/graph/README.md", "Neighbouring voltage ranges"),
    "procedure": (_TRAINING, "Validation is optional, and what changes without it"),
    "validation_fraction": (_TRAINING, "Validation is optional, and what changes without it"),
    "early_stopping": (_TRAINING, "Validation is optional, and what changes without it"),
    "early_stopping_patience": (_TRAINING, "Validation is optional, and what changes without it"),
    "window_size": (_PIPELINE, "5 — Cut into windows"),
    "window_stride": (_PIPELINE, "5 — Cut into windows"),
    "rul_max": (_PIPELINE, "1 — Cap the labels"),
    "clip_test_labels": (_PIPELINE, "1 — Cap the labels"),
    "smoothing": (_PIPELINE, "2 — Smooth each sensor"),
    "smoothing_alpha": (_PIPELINE, "2 — Smooth each sensor"),
    "normalization": (_PIPELINE, "Rescale each sensor"),
    "temporal": ("docs/learn/09_temporal.md", "Choose a route"),
    "temporal=lstm": ("docs/learn/09_temporal.md", "One LSTM per sensor"),
    "temporal=last_cycle": (_MODEL, "The stage left out by default"),
    "temporal=gru": ("docs/learn/09_temporal.md", "One GRU per sensor"),
    "temporal=tcn": ("docs/learn/09_temporal.md", "One TCN per sensor"),
    "temporal=mean_window": (_TEMPORAL, "The stages"),
    "temporal=window_summary": (_TEMPORAL, "`window_summary` — three numbers a person could read off a plot"),
    "temporal=raw_window": (_TEMPORAL, "`raw_window` — kept, named, and gated"),
    "temporal_hidden": ("docs/learn/09_temporal.md", "One LSTM per sensor"),
    "temporal_out_features": ("docs/learn/09_temporal.md", "4 — Turn into numbers per sensor"),
    "shared_across_sensors": ("docs/learn/09_temporal.md", "One LSTM for all sensors"),
    "spatial": (_MODEL, "1 — Graph layer 1"),
    "spatial=none": ("entry", "A-42"),
    "spatial=rgcn": ("entry", "A-46"),
    "graph": (_GRAPHS, "1 — Sensor graph"),
    "graph=physics": ("src/thesis_gnn_rul_xai/graph/README.md", "Where this graph comes from"),
    "graph=complete": ("entry", "A-19"),
    "graph=correlation": ("src/thesis_gnn_rul_xai/graph/README.md", "The graph built from the data instead"),
    "adjacency_normalization": ("src/thesis_gnn_rul_xai/graph/README.md", "Normalising the matrix before use"),
    "gcn_hidden": (_MODEL, "1 — Graph layer 1"),
    "gcn_bias": (_MODEL, "1 — Graph layer 1"),
    "fc_hidden": (_MODEL, "5 — Fully connected"),
    "epochs": (_MODEL, "Training"),
    "batch_size": (_MODEL, "Training"),
    "learning_rate": (_TRAINING, "The learning-rate schedule"),
    "final_learning_rate": (_TRAINING, "The learning-rate schedule"),
    "lr_schedule": (_TRAINING, "The learning-rate schedule"),
    "seed": ("docs/learn/06_reading_results.md", "One seed is not a result"),
    "seeds": ("docs/learn/06_reading_results.md", "One seed is not a result"),
    "fixed_split": ("docs/learn/06_reading_results.md", "One seed is not a result"),
    "device": (_TRAINING, "What one run does"),
    "explain=shap": ("docs/learn/10_dynamic_shap.md", "3 — Average what each sensor adds"),
    "explain=occlusion": ("docs/learn/10_dynamic_shap.md", "3 — Average what each sensor adds"),
    "explain=walks": ("docs/learn/11_gnn_lrp.md", "1 — Follow the graph calculation"),
    "explain=gamma": ("docs/learn/11_gnn_lrp.md", f"The rule, and its setting {_GAMMA}"),
    "explain=engine": ("docs/learn/10_dynamic_shap.md", "5 — Repeat along an engine's history"),
    "explain=test": ("docs/learn/03_explainability.md", "Why a number is not enough"),
    "explain=every": ("docs/learn/10_dynamic_shap.md", "5 — Repeat along an engine's history"),
}

# Diagram steps link by their displayed names; a shared picture does not imply
# a shared operation (the last reading and the last hidden state differ).
_STEP_DOCUMENTS = {
    **dict.fromkeys(("Training engines", "Test engines", "Calculate training labels",
                     "Select 14 sensor columns for model inputs"), "docs/learn/01_the_problem.md"),
    **dict.fromkeys(("Cap the labels", "Smooth each sensor", "Hold engines back", "Find operating conditions",
                     "Rescale each sensor", "Cut into windows"), _PIPELINE),
    **dict.fromkeys(("Split by sensor", "One LSTM per sensor", "One LSTM for all sensors",
                     "One GRU per sensor", "One GRU for all sensors", "Keep the last hidden state",
                     "One TCN per sensor", "One TCN for all sensors",
                     "Turn into numbers per sensor", "Keep the last reading", "Average the window",
                     "Last reading", "Average", "Change over the window", "Three numbers per sensor",
                     "Pass every cycle"), "docs/learn/09_temporal.md"),
    **dict.fromkeys(("Sensor graph", "Rescale the graph"), _GRAPHS),
    **dict.fromkeys(("Graph layer 1", "Graph layer 2", "Graph layer 3", "Flatten", "Fully connected",
                     "Predicted life fraction", "Scale to cycles"), _MODEL),
    # The steps only N-CMAPSS has (assumptions A-47 to A-49), explained on its page.
    **dict.fromkeys(("Average each flight", "Development engines", "Test engines to failure", "Read the labels", "Read the test labels",
                     "Keep the answer key aside", "Select 18 inputs for the model", "One condition for rescaling"),
                    "docs/resources/ncmapss.md"),
    # The steps only the battery cells have (assumptions A-55, A-57 and A-59).
    **dict.fromkeys(("Pick the cells", "Read the three losses", "Training cells", "Test cells",
                     "Work out the labels", "Keep the cause of death aside", "Use the three losses as inputs",
                     "One condition for every check-up"), "docs/resources/battery.md"),
    # ASSUMPTION A-46: the steps of the graph layers with labelled connections.
    "Label the connections": "src/thesis_gnn_rul_xai/graph/README.md",
    **dict.fromkeys(("Labelled graph layer 1", "Labelled graph layer 2", "Labelled graph layer 3"),
                    "src/thesis_gnn_rul_xai/models/README.md"),
}

_STEP_HEADINGS = {
    "Select 14 sensor columns for model inputs": "3 — Select 14 sensor columns for model inputs",
    "Cap the labels": "1 — Cap the labels",
    "Smooth each sensor": "2 — Smooth each sensor",
    "Hold engines back": "3 — Hold engines back",
    "Cut into windows": "5 — Cut into windows",
    "Sensor graph": "1 — Sensor graph",
    "Rescale the graph": "2 — Rescale the graph",
    "Split by sensor": "1 — Split by sensor",
    "Keep the last hidden state": "3 — Keep the last hidden state",
    # One section explains the TCN with and without its filters shared.
    "One TCN for all sensors": "One TCN per sensor",
    "Turn into numbers per sensor": "4 — Turn into numbers per sensor",
    "Last reading": "Keep the last reading",
    "Average": "Average the window",
    "Graph layer 1": "1 — Graph layer 1",
    "Graph layer 2": "2 — Graph layer 2",
    "Graph layer 3": "3 — Graph layer 3",
    "Flatten": "4 — Flatten",
    "Fully connected": "5 — Fully connected",
    "Predicted life fraction": "6 — Predicted life fraction",
    "Scale to cycles": "7 — Scale to cycles",
    "Label the connections": "Labels for the connections",
    **dict.fromkeys(("Average each flight", "Development engines", "Test engines to failure", "Read the labels", "Read the test labels",
                     "Keep the answer key aside", "Select 18 inputs for the model", "One condition for rescaling"),
                    "How this project reads N-CMAPSS"),
    **dict.fromkeys(("Pick the cells", "Read the three losses", "Training cells", "Test cells",
                     "Work out the labels", "Keep the cause of death aside", "Use the three losses as inputs",
                     "One condition for every check-up"), "How this project reads the cells"),
    **dict.fromkeys(("Labelled graph layer 1", "Labelled graph layer 2", "Labelled graph layer 3"),
                    "Graph layers with labelled connections"),
}
_READ_MORE.update({f"operation={name}": (path, _STEP_HEADINGS.get(name, name))
                   for name, path in _STEP_DOCUMENTS.items()})
_READ_MORE.update({f"temporal={value}": (_STEP_DOCUMENTS[name], name) for value, name in {
    "last_cycle": "Keep the last reading", "mean_window": "Average the window",
    "window_summary": "Three numbers per sensor", "raw_window": "Pass every cycle",
}.items()})


def read_more(key: str) -> str:
    """The site address of the documentation for a setting or option."""
    from ..markup import slugify

    path, heading = _READ_MORE[key]
    return f"#/entry/{heading}" if path == "entry" else f"#/doc/{path}#{slugify(heading)}"


def _with_more(item: Mapping[str, Any], key: str) -> dict[str, Any]:
    """A setting, option or procedure with the address of its Read more, when it has one."""
    return {**item, "more": read_more(key)} if key in _READ_MORE else dict(item)


# -- settings ---------------------------------------------------------------


def _number(spec: Mapping[str, Any], value: Any, integer: bool) -> float | int:
    """One numeric setting, converted and checked against its range."""
    if isinstance(value, bool):
        raise SettingsError(f"{spec['label']} must be a number, got {value!r}.")
    try:
        number = int(value) if integer and float(value) == int(float(value)) else float(value)
    except (TypeError, ValueError):
        raise SettingsError(f"{spec['label']} must be a number, got {value!r}.") from None
    if integer and not isinstance(number, int):
        raise SettingsError(f"{spec['label']} must be a whole number, got {value!r}.")
    if not math.isfinite(number) or not spec["min"] <= number <= spec["max"]:
        label = f"{spec['label']} (Seeds)" if spec["key"] == "seeds" else spec["label"]
        raise SettingsError(
            f"{label} must lie between {spec['min']} and {spec['max']}, got {value!r}."
        )
    return number


def validate_settings(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Every setting, checked and filled from its default. Unknown keys are refused."""
    if not isinstance(payload, Mapping):
        raise SettingsError("The settings must be a JSON object.")
    unknown = set(payload) - set(_BY_KEY)
    if unknown:
        raise SettingsError(f"Unknown setting(s): {sorted(unknown)}.")

    settings: dict[str, Any] = {}
    for spec in FIELDS:
        value = payload.get(spec["key"], spec["default"])
        kind = spec["kind"]
        if kind == "choice":
            allowed = [choice["value"] for choice in spec["choices"]]
            if value not in allowed:
                raise SettingsError(f"{spec['label']} must be one of {allowed}, got {value!r}.")
        elif kind == "bool":
            if not isinstance(value, bool):
                raise SettingsError(f"{spec['label']} must be true or false, got {value!r}.")
        elif kind == "int":
            value = _number(spec, value, integer=True)
        elif kind == "float":
            value = float(_number(spec, value, integer=False))
        elif kind == "widths":
            if not isinstance(value, list | tuple) or len(value) != spec["length"]:
                raise SettingsError(
                    f"{spec['label']} must be {spec['length']} widths: the graph layers "
                    "are held at Table 4's three."
                )
            value = [_number(spec, width, integer=True) for width in value]
        settings[spec["key"]] = value
    # The dataset is named twice, by its own setting and by the sub-dataset;
    # the two must agree, and the dataset decides the graphs and scalings.
    refusal = dataset_refusal(settings)
    if refusal:
        raise SettingsError(refusal)
    # The form offers neither graph drawn at random, so the check above refuses
    # them first; this keeps the training script's own refusal in force should
    # it ever offer one.
    refusal = fixed_graph_refusal(settings)
    if refusal:
        raise SettingsError(refusal)
    # ASSUMPTION A-46 and A-51: the labels belong to the physics graph's 41
    # connections and to the zhou graph's, so the training script refuses
    # labelled graph layers on any other graph.
    if settings["spatial"] == "rgcn":
        refusal = rgcn_refusal(settings["graph"], sensor_set_of(settings))
        if refusal:
            raise SettingsError(refusal)
    return settings


def dataset_refusal(settings: Mapping[str, Any]) -> str:
    """Why the chosen dataset cannot take these settings, or an empty string when it can."""
    spec = dataset_spec(settings["dataset"])
    if dataset_of_subset(settings["subset"]) != spec.key:
        return f"{settings['subset']} is not a sub-dataset of {spec.label}; choose one of {list(spec.subsets)}."
    for key, offered in (("graph", spec.graphs_for(spec.sensor_sets[0])), ("normalization", spec.normalizations)):
        if settings[key] not in offered:
            return (f"{spec.label} cannot take {_BY_KEY[key]['label']} {settings[key]!r}; it offers "
                    f"{list(offered)} (data/datasets/README.md says why).")
    return ""


def sensor_set_of(settings: Mapping[str, Any]) -> str:
    """The sensor set a run of these settings uses: the dataset's first (the paper's 14 for C-MAPSS)."""
    return dataset_spec(settings.get("dataset") or CMAPSS.key).sensor_sets[0]


def fixed_graph_refusal(settings: Mapping[str, Any]) -> str:
    """Why scripts/train.py would refuse one graph drawn at random for every seed, or an empty string."""
    # ASSUMPTION A-41: a random or rewired graph is drawn from the seed the data
    # is prepared under. With no engine held back every seed is prepared under
    # its own seed, so the same held-back engines for every seed cannot give
    # every seed one graph, and the training script refuses the combination.
    if (settings.get("graph") in ("random", "rewired") and settings.get("fixed_split")
            and not float(settings.get("validation_fraction") or 0.0)):
        return ("Same held-back engines for every seed, with a graph drawn at random, needs engines held "
                "back: with none, every seed is prepared under its own seed and would be given a graph "
                "of its own, so the training script refuses these settings.")
    return ""


def paper_row_for(
    subset: str, temporal: str | None, graph: str | None, spatial: str | None = None
) -> tuple[dict[str, Any] | None, str]:
    """The row of the paper a configuration may be set beside, or why there is none."""
    if subset not in CMAPSS.subsets:
        # Wen et al. (2026) report C-MAPSS only (their Table 5).
        return None, (f"The paper reports C-MAPSS only, so no row describes a run on {subset} "
                      f"({dataset_spec(dataset_of_subset(subset)).label}).")
    # A run stored before the graph layers could be left out recorded no
    # choice, and every such run has them.
    spatial = spatial or "gcn"
    if spatial == "none":
        # ASSUMPTION A-42: without graph layers the temporal stage's numbers go
        # straight into the fully connected layers. With the LSTM stage that is
        # the w/o GCN row whatever sensor graph was asked for, since none is used.
        if temporal is None:
            return None, "The run did not record its temporal stage, so no row can be chosen."
        if temporal != "lstm":
            return None, ("Two parts are removed at once: the graph layers, and the paper's LSTM stage; "
                          "Table 11 removes one at a time.")
        return _row("without_gcn", subset), ""
    if spatial == "rgcn":
        # ASSUMPTION A-46: no row of the paper has labelled connections.
        return None, ("The paper's connections carry no labels, and none of its rows has graph layers with "
                      "a set of multipliers for each kind of connection, so no row describes this run.")
    if graph == "correlation":
        # ASSUMPTION A-19: only every sensor joined is set beside the w/o Physics
        # prior row. The paper describes no graph built from correlations for its
        # network (A-27) and never says what that row used, so whether it was a
        # graph like this one cannot be told from it.
        return None, ("The paper describes no graph built from correlations for its network, and "
                      "never says what its w/o Physics prior row used instead; only every sensor "
                      "joined is set beside that row, so no row describes this run.")
    if graph in ("random", "rewired"):
        # ASSUMPTION A-41: no row for these two graphs is this project's choice.
        # The paper never says what its w/o Physics prior row used, so whether
        # it trained on a graph like these cannot be told from it.
        drawn = "a graph drawn at random" if graph == "random" else "a rewiring of its graph"
        return None, (f"The paper never describes {drawn}, and never says what its w/o Physics "
                      "prior row used instead; only every sensor joined is set beside that row, "
                      "so no row describes this run.")
    if graph in ("zhou", "ren"):
        # ASSUMPTION A-45: another study's physical graph is set beside no row,
        # as scripts/train.py says: the paper describes none for its network.
        drawn = "Zhou et al.'s rules" if graph == "zhou" else "Ren et al.'s coupled pairs"
        return None, (f"The paper describes no graph from {drawn} for its network, and never says what "
                      "its w/o Physics prior row used instead; only every sensor joined is set beside "
                      "that row, so no row describes this run.")
    for variant in ABLATIONS:
        if variant["settings"] == {"temporal": temporal, "graph": graph, "spatial": spatial}:
            return _row(variant["key"], subset), ""
    if temporal is None:
        return None, "The run did not record its temporal stage, so no row can be chosen."
    if temporal == "last_cycle" and graph == "complete":
        return None, "Two parts are removed at once; Table 11 removes one at a time."
    return None, "The paper has no row for this temporal stage."


def _row(key: str, subset: str) -> dict[str, Any]:
    """One published row's four measures, as the page shows them."""
    row = published_row(key, subset)
    return {"key": row.key, "label": row.label, "source": row.source, "rmse": row.rmse,
            "score": row.score, "r2": row.r2, "asue": row.asue}


# The one vocabulary the page uses for temporal stages and explanation methods.
_STAGE_NAMES = {"lstm": "LSTM", "gru": "GRU", "tcn": "TCN", "last_cycle": "w/o LSTM",
                "mean_window": "window average", "window_summary": "window summary",
                "raw_window": "whole window"}
_METHOD_NAMES = {"shap": "Exact Shapley values", "occlusion": "Occlusion",
                 "walks": "Walks through the sensor graph"}
