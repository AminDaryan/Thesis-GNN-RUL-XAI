# Code map

**What this page is for.** The repository has grown past the point where a
reader, a person or an AI assistant, can hold it in mind at once. This page is
the one place that says which file does what, where each kind of fact lives,
and which files to change for the common kinds of change. It states no result
and no fact about a paper; those live in the pages it links to.

`tests/test_codemap.py` checks that every Python module and script in the
repository is listed here and that every path named in the tables exists, so
this page cannot silently fall behind the code. The one-line descriptions are
the first line of each module's own docstring; when a module's job changes,
change its docstring and the line here together.

## How to read this repository, in order

1. `CLAUDE.md` (`AGENTS.md` for other assistants): the working rules. Rule 1: no
   fact about a paper from memory.
2. This page, to find the file.
3. The `README.md` in that file's folder: every function, its real input and
   output, and the judgement calls made there.
4. `docs/assumptions/README.md`: every choice not taken from a paper, one file
   each, with `# ASSUMPTION A-xx:` comments at the point of use in the code
   (search for the number to find every place it applies).
5. `docs/PENDING.md`: what is known to be wrong, unmeasured or unfinished.

## The data flow of one run

```
scripts/train.py
  └─ config.py: PreprocessingConfig (the subset decides the dataset)
      └─ data/pipeline: run_preprocessing
          ├─ data/datasets: DatasetSpec of C-MAPSS, N-CMAPSS or the battery cells
          ├─ step 1    data/loading (C-MAPSS .txt), data/ncmapss (N-CMAPSS .h5) or data/battery (.mat)
          ├─ step 2    data/sensors: diagnose the signals
          ├─ steps 3-4 data/sensors picks the graph nodes; data/labeling caps the label
          ├─ step 5    data/smoothing
          ├─ step 6    data/windowing: engines held back for validation
          ├─ step 7    data/normalization: fitted on training engines only
          ├─ step 8    data/windowing: windows
          ├─ step 9    the split of step 6 applied
          └─ graph/adjacency, graph/controls, graph/published, graph/battery: the sensor graph
  └─ models/estgnn (+ models/temporal, models/layers, graph/relations for R-GCN)
  └─ training/run: train, predict, score with evaluation/metrics
  └─ reports/<run>/: summary.json, results.csv, the two configs; seed_<n>/model.pt and predictions
scripts/explain.py ─ explain/shap, explain/occlusion, explain/walks on a stored run
scripts/docs_ui.py ─ docsite/server: the app; the playground runs the scripts above
```

## Where each kind of fact lives

| Fact | Its one home |
|---|---|
| Which datasets exist, and what each offers (subsets, sensor sets, graphs, rescalings, how test engines are scored) | `src/thesis_gnn_rul_xai/data/datasets/__init__.py` |
| The C-MAPSS sensors, the N-CMAPSS inputs, and every named sensor set | `src/thesis_gnn_rul_xai/data/sensors/__init__.py` |
| The N-CMAPSS file layout, health parameters, Table 2 facts and download link | `src/thesis_gnn_rul_xai/data/ncmapss/__init__.py` |
| The battery files, which cells are kept, the simulation's equations and the answer key | `src/thesis_gnn_rul_xai/data/battery/__init__.py` |
| The C-MAPSS file layout, expected counts and download link | `src/thesis_gnn_rul_xai/data/loading/__init__.py` |
| Every preprocessing setting and its default | `src/thesis_gnn_rul_xai/config.py` |
| Every network setting | `src/thesis_gnn_rul_xai/models/config.py` |
| Every training setting | `src/thesis_gnn_rul_xai/training/config.py` |
| The figures Wen et al. (2026) print | `src/thesis_gnn_rul_xai/evaluation/published.py` |
| The paper's sensor graph (Table 3) | `src/thesis_gnn_rul_xai/graph/adjacency.py` |
| What the playground offers and how a request is checked | `src/thesis_gnn_rul_xai/docsite/playground/settings.py` |
| Where each sensor sits on the engine drawing | `src/thesis_gnn_rul_xai/docsite/assets/engine-view.js` |
| Every judgement call | `docs/assumptions/` |
| Every finding | `docs/findings/` |
| Every citation | `docs/REFERENCES.md` |

The rule behind this table: a fact is written once and imported everywhere
else. A page or a test that needs a dataset's subsets asks
`data/datasets`; it does not type "FD001" again.

## Which files to change for common changes

**A new dataset.** A `DatasetSpec` in `data/datasets`; its sensor set in
`data/sensors`; a reader folder beside `data/ncmapss` with its own README; one
branch in `_load` of `data/pipeline`; its markers in `docsite/assets/engine-view.js`
if it gets a drawing; its page in `docs/resources/` and a line in
`docsite/catalog.py`; one assumption file for every choice its source does not
make. The playground picks up the rest from `DATASETS`.

**A new sensor graph.** A builder in `graph/` (with its source, or an
assumption entry), its name in `config.py`, a branch in the sensor-graph part
of `data/pipeline`, and its name in the `graphs` of each dataset that may use
it. To offer it in the playground as well: a choice in the `graph` field of
`docsite/playground/settings.py` and a branch in `_network` and
`_graph_steps` of `docsite/playground/design.py`, which draw it.

**Labels for a graph's connections** (for the graph layers with labelled
connections). The graph's name in `LABELLED_GRAPHS` and a branch in
`relation_names` and `relation_table` of `graph/relations.py`, with the
import-time check that the labels join exactly the graph's pairs; `rgcn_refusal`
then lets the playground and `scripts/train.py` offer the layers on it.

**A new temporal stage or explainer.** `models/temporal/` or `explain/`, its
setting in the matching config, and the playground's choice list in
`docsite/playground/settings.py`.

**A new playground setting.** `docsite/playground/settings.py` (the field and
its check), `docsite/playground/commands.py` (the command it becomes), and
`docsite/assets/playground.js` only if it needs its own drawing.

## Every module

Each row's text is the module's own first docstring line.

### The package root

| Module | What it does |
|---|---|
| `src/thesis_gnn_rul_xai/__init__.py` | Predicts how many flights an aircraft engine has left, and explains why. |
| `src/thesis_gnn_rul_xai/config.py` | Every setting that controls the preparation of the data, in one object. |

### `data`

| Module | What it does |
|---|---|
| `src/thesis_gnn_rul_xai/data/__init__.py` | Turns the raw NASA files, C-MAPSS text files or an N-CMAPSS .h5 file, into arrays the network can be given. |
| `src/thesis_gnn_rul_xai/data/datasets/__init__.py` | The two datasets the pipeline can read, and every fact that differs between them, in one place. |
| `src/thesis_gnn_rul_xai/data/labeling/__init__.py` | Caps the label at a ceiling, so a healthy engine is just labelled "healthy". |
| `src/thesis_gnn_rul_xai/data/loading/__init__.py` | Reads the three raw C-MAPSS text files and works out a label for every row. |
| `src/thesis_gnn_rul_xai/data/battery/__init__.py` | Reads the simulated NMC811 battery cells and turns every check-up into one row, with the answer key kept apart. |
| `src/thesis_gnn_rul_xai/data/ncmapss/__init__.py` | Reads one N-CMAPSS file and turns it into one row per flight, with the answer key kept apart. |
| `src/thesis_gnn_rul_xai/data/normalization/__init__.py` | Puts the 14 sensors on a comparable scale before the network sees them. |
| `src/thesis_gnn_rul_xai/data/pipeline/__init__.py` | Runs every preparation step in order and hands back arrays ready for training. |
| `src/thesis_gnn_rul_xai/data/sensors/__init__.py` | Names the 21 C-MAPSS sensors and the 18 N-CMAPSS inputs, and holds every named set a run can be given. |
| `src/thesis_gnn_rul_xai/data/smoothing/__init__.py` | Smooths out the jitter in the sensor readings, one engine at a time. |
| `src/thesis_gnn_rul_xai/data/windowing/__init__.py` | Cuts each engine's history into short fixed-length pieces, one per example. |

### `graph`

| Module | What it does |
|---|---|
| `src/thesis_gnn_rul_xai/graph/__init__.py` | Builds the sensor graph the network passes messages over. |
| `src/thesis_gnn_rul_xai/graph/adjacency.py` | The table of which sensors are wired to which, and the tools to inspect it. |
| `src/thesis_gnn_rul_xai/graph/controls.py` | Sensor graphs with the engineering graph's number of connections but none of its knowledge. |
| `src/thesis_gnn_rul_xai/graph/battery.py` | The two graphs of a battery cell: its three losses joined by the plating equations, and its 14 voltage windows in a chain. |
| `src/thesis_gnn_rul_xai/graph/published.py` | Sensor graphs that other published turbofan studies draw from engine physics, rebuilt on this project's sensors; for Zhou et al.'s, the physical process behind each connection too. |
| `src/thesis_gnn_rul_xai/graph/relations.py` | A label for each connection of the two graphs built for stated reasons: the paper's 41 by its five construction steps, Zhou et al.'s by their five physical processes. Not in the paper. |

### `models`

| Module | What it does |
|---|---|
| `src/thesis_gnn_rul_xai/models/__init__.py` | The network itself. |
| `src/thesis_gnn_rul_xai/models/config.py` | Every setting that decides the shape of the network, in one object a run can record. |
| `src/thesis_gnn_rul_xai/models/estgnn.py` | The whole network, built from the layers in layers.py. |
| `src/thesis_gnn_rul_xai/models/layers.py` | One layer of the network: mix each sensor with its neighbours, then reweigh. |
| `src/thesis_gnn_rul_xai/models/temporal/__init__.py` | Turns each sensor's window of cycles into the numbers its graph node carries. |

### `training`

| Module | What it does |
|---|---|
| `src/thesis_gnn_rul_xai/training/__init__.py` | Trains the network, and records the settings that were used. |
| `src/thesis_gnn_rul_xai/training/config.py` | The settings for one training run, with the paper's values as the defaults. |
| `src/thesis_gnn_rul_xai/training/run.py` | Trains the network, predicts with it, and scores it. |
| `src/thesis_gnn_rul_xai/training/stored.py` | Finds a finished run in reports/ and loads one of its trained networks back. |

### `evaluation`

| Module | What it does |
|---|---|
| `src/thesis_gnn_rul_xai/evaluation/__init__.py` | Scores a set of predictions with the paper's four measures. |
| `src/thesis_gnn_rul_xai/evaluation/metrics.py` | The four measures used to score predictions. |
| `src/thesis_gnn_rul_xai/evaluation/published.py` | The figures Wen et al. (2026) print, transcribed once so every page quotes the same ones. |

### `explain`

| Module | What it does |
|---|---|
| `src/thesis_gnn_rul_xai/explain/__init__.py` | Works out how much each sensor, and each walk through the sensor graph, moved a prediction. |
| `src/thesis_gnn_rul_xai/explain/connections.py` | How far the prediction moves when one connection of the sensor graph is removed and the graph rescaled. Not in the paper. |
| `src/thesis_gnn_rul_xai/explain/battery_truth.py` | Sets the explanations of a battery run beside what the simulation really did to each cell. |
| `src/thesis_gnn_rul_xai/explain/ground_truth.py` | How far each N-CMAPSS sensor moves with the simulated wear, flight conditions held fixed: the answer key for the explanations. |
| `src/thesis_gnn_rul_xai/explain/flipping.py` | The GNN-LRP paper's own check of an explanation: add or remove sensors in the order it ranks them and follow the score. Not in the main paper. |
| `src/thesis_gnn_rul_xai/explain/occlusion.py` | How far the prediction moves when one sensor at a time is swapped for its baseline. Not in the paper. |
| `src/thesis_gnn_rul_xai/explain/plots.py` | Draws how each sensor's contribution to the prediction moves over one engine's life. |
| `src/thesis_gnn_rul_xai/explain/seeds.py` | Exact Shapley values for every saved network of a stored run, one network at a time. |
| `src/thesis_gnn_rul_xai/explain/shap.py` | How much each of the 14 sensors moved one prediction, in flight cycles. |
| `src/thesis_gnn_rul_xai/explain/walks.py` | How much of one prediction travelled along each walk through the sensor graph (GNN-LRP). Not in the paper. |

### `utils`

| Module | What it does |
|---|---|
| `src/thesis_gnn_rul_xai/utils/__init__.py` | Small helpers the rest of the project shares: paths, seeding, logging. |
| `src/thesis_gnn_rul_xai/utils/logging_setup.py` | Sets up where the progress messages the rest of the code prints end up. |
| `src/thesis_gnn_rul_xai/utils/paths.py` | Finds the project folder and the data, report and figure folders inside it, and measures a path against Windows' limit. |
| `src/thesis_gnn_rul_xai/utils/provenance.py` | Which code produced a stored result, and when: the stamp rule 3a asks every run to carry. |
| `src/thesis_gnn_rul_xai/utils/seeding.py` | Fixes random numbers so a run can be repeated exactly. |

### `docsite`

| Module | What it does |
|---|---|
| `src/thesis_gnn_rul_xai/docsite/__init__.py` | The local documentation website: every README and notebook, in a browser. |
| `src/thesis_gnn_rul_xai/docsite/catalog.py` | Finds every document in the repository and arranges them for the website. |
| `src/thesis_gnn_rul_xai/docsite/figures.py` | Draws the website's diagrams, every one of them from this repository's data. |
| `src/thesis_gnn_rul_xai/docsite/markup.py` | Turns one Markdown file into the HTML the documentation website shows. |
| `src/thesis_gnn_rul_xai/docsite/notebooks.py` | Shows a notebook in the browser, and starts JupyterLab when asked to. |
| `src/thesis_gnn_rul_xai/docsite/playground/__init__.py` | The playground behind the website: checks settings, runs the real scripts, and reads what they stored. |
| `src/thesis_gnn_rul_xai/docsite/playground/commands.py` | The commands a checked request becomes, and everything the page needs to draw its form. |
| `src/thesis_gnn_rul_xai/docsite/playground/battery.py` | The battery cells' answer key, set beside an explanation: each cell's curve, its true losses and what ended its life. |
| `src/thesis_gnn_rul_xai/docsite/playground/design.py` | What the Design tab shows before anything runs: the data, the cautions, the network and each box's flowchart. |
| `src/thesis_gnn_rul_xai/docsite/playground/jobs.py` | The queue that runs one playground script at a time, follows its progress and stops it. |
| `src/thesis_gnn_rul_xai/docsite/playground/runs.py` | The runs and explanations stored in reports/, read for the page, and two runs compared. |
| `src/thesis_gnn_rul_xai/docsite/playground/settings.py` | Every setting the playground offers, where each default comes from, and how a request is checked. |
| `src/thesis_gnn_rul_xai/docsite/results.py` | Reads the assumptions log and the last re-check of its numbers, for the website. |
| `src/thesis_gnn_rul_xai/docsite/server.py` | The local web server behind the documentation website. |
| `src/thesis_gnn_rul_xai/docsite/worked_example.py` | Trace one real window through a named saved network for the documentation. |

### Front-end files of the app (`src/thesis_gnn_rul_xai/docsite/assets/`)

| File | What it does |
|---|---|
| `src/thesis_gnn_rul_xai/docsite/assets/shell.html` | The one HTML page; everything else is drawn into it. |
| `src/thesis_gnn_rul_xai/docsite/assets/app.js` | Routing, document pages, and mounting each live figure. |
| `src/thesis_gnn_rul_xai/docsite/assets/playground.js` | The playground: the settings form, the pipeline boxes and their flowcharts, runs and explanations. |
| `src/thesis_gnn_rul_xai/docsite/assets/engine-view.js` | The engine drawing with each sensor's place, for C-MAPSS and N-CMAPSS, and the explanation overlay. |
| `src/thesis_gnn_rul_xai/docsite/assets/engine-3d.js` | The 3D engine view. |
| `src/thesis_gnn_rul_xai/docsite/assets/cell-view.js` | A battery cell's three losses as graph nodes (or its charge curve, for the 14-range runs), the explanation and what the simulation really did. |
| `src/thesis_gnn_rul_xai/docsite/assets/app.css` | All styles. |

## Every script

| Script | What it does |
|---|---|
| `scripts/baselines.py` | Sets ordinary models beside a stored run's networks, seed by seed, on the same test engines. |
| `scripts/check_prose.py` | Catch borrowed words used in the documentation without being explained. |
| `scripts/docs_ui.py` | Open the documentation in a browser. |
| `scripts/explain.py` | Explain a stored training run. |
| `scripts/fetch_references.py` | Fetch the cited papers. |
| `scripts/battery_truth.py` | Do the explanations of a battery run point to the true cause? |
| `scripts/ground_truth.py` | Measure how far each N-CMAPSS sensor moves with the simulated wear, and set a run's stored explanations beside it. |
| `scripts/list_runs.py` | Write one table of every stored training run in reports/, with all its settings and both errors. |
| `scripts/measure_walks.py` | Measure walk explanations over every saved seed of a stored run. |
| `scripts/prepare_data.py` | Data preparation helper. |
| `scripts/run_sensitivity.py` | Run and summarize the predefined five-seed sensitivity study. |
| `scripts/train.py` | Train the graph network and score it. |
| `scripts/verify_claims.py` | Recompute the tables of the assumptions log and check them against what is written. |
