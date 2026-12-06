# `ncmapss` — one N-CMAPSS file, read as one row per flight

**The problem.** An N-CMAPSS file is not a text table like C-MAPSS's. It is
one HDF5 (`.h5`) file per sub-dataset, holding millions of rows recorded many
times per flight (DS01 alone has a size of 7.6 M; Arias Chao et al., 2021,
Table 2). Next to the sensor readings it holds the answer: the health
parameters the simulation changed to wear the engine. This folder reads the
file, reduces it to one row per flight, and keeps the answer in a separate
table so it cannot reach the network by mistake.

## What the file holds

The keys are those of Table 3 of Arias Chao et al. (2021). Each of the groups
below comes as `*_dev` (development engines), `*_test` (test engines) and
`*_var` (the variable names).

| Key | What | Paper | Used here as |
|---|---|---|---|
| `W` | 4 flight conditions: alt, Mach, TRA, T2 | Table 4 | network input |
| `X_s` | 14 measured sensors | Table 5 | network input |
| `X_v` | 14 virtual sensors | Table 6 | not read |
| `T` | 10 health parameters θ | Table 7 | answer key (`health`) |
| `Y` | remaining life in flights | Table 3 | label |
| `A` | unit, cycle, Fc, hs | Table 8 | engine and flight number; `Fc` and `hs` go to the answer key |

Why each signal is or is not an input is written up with its sources
([assumption A-47](../../../../docs/assumptions/A-47.md)).

## What `load_ncmapss_subset(subset, data_dir=..., cache_dir=...)` does

1. **Finds the file.** `find_subset_file` looks under `data_dir` for
   `N-CMAPSS_{subset}-*.h5` (NASA's names carry a number, such as
   `N-CMAPSS_DS02-006.h5`). It stops with the download link when there is
   none, and stops when there are two, so it is always clear which file a run
   used.
2. **Checks the names.** The `*_var` lists must hold exactly the names of
   Tables 4, 5, 7 and 8. Columns are reordered by name, never by position, so
   a file that stores them in another order is still read correctly; a file
   with a missing or extra name is refused.
3. **Averages each flight** ([A-48](../../../../docs/assumptions/A-48.md)). The
   file is read 500,000 rows at a time; sums and counts are added per engine
   and flight, so a flight split between two blocks gets the same mean as if
   read at once. The label and `hs` take the flight's first sample. How far
   the label varies within a flight is recorded in the diagnostics; flights
   whose `hs` changes inside them are logged.
4. **Splits.** Development engines become `train`, test engines `test`. An
   engine found in both stops the load (that would leak test engines).
   `test_rul` holds each test engine's label at its last flight, for the parts
   of the code that ask for one per engine; with `test_windows="all"`
   ([A-49](../../../../docs/assumptions/A-49.md)) every window is scored.
5. **Checks the engine count** against Table 2 and warns on a mismatch. The
   five DS08 files have no count in the paper, so they are not checked.
6. **Returns an `NCMAPSSData`**: `train`, `test` and `test_rul` as for C-MAPSS,
   plus `health` (θ, `hs`, `Fc`, split, per flight) and `diagnostics`.
   `health` is for checking explanations afterwards. Nothing in the pipeline
   reads it.

## The cache

Reading a whole file takes a while, so the per-flight tables are written as
CSV to `cache_dir` (the pipeline uses `data/processed/ncmapss/`), with a
`_source.json` beside them that records the file's name, size and
modification time and the version of the averaging rule. The cache is used
only when all four match, so a changed file or a changed rule is read afresh.

## Reading the file needs h5py

`h5py` is imported only when a file is read, so C-MAPSS runs do not need it.
It is among the package's dependencies, so `pip install -e .` installs it, as
does `requirements.txt`; the older `pip install -e ".[ncmapss]"` still works.
A sub-dataset already in the cache loads without it.

When it is missing, `read_flights` raises an `ImportError` from
`missing_h5py_message`. The message names the Python that is running, which
may not be the one the package was installed into: the playground starts its
jobs with the Python that runs the website. It then gives the command that
installs `h5py` into that same Python, `"<that python>" -m pip install h5py`.

## Getting the files

NASA's Prognostics Center of Excellence repository, entry 17, "Turbofan
Engine Degradation Simulation Data Set 2" (`DOWNLOAD_URL` in `__init__.py`):

https://phm-datasets.s3.amazonaws.com/NASA/17.+Turbofan+Engine+Degradation+Simulation+Data+Set+2.zip

Unpack it and put the `.h5` files into `data/raw/ncmapss/`, or any other
folder under `data/raw/`: `find_subset_file` searches them all and stops if it
finds the same sub-dataset twice
([`data/raw/README.md`](../../../../data/raw/README.md)).

## Reference

Arias Chao, M., Kulkarni, C., Goebel, K., & Fink, O. (2021). Aircraft engine
run-to-failure dataset under real flight conditions for prognostics and
diagnostics. *Data, 6*(1), 5. https://doi.org/10.3390/data6010005
