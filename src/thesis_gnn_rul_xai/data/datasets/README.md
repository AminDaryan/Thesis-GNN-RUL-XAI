# `datasets` — what each dataset offers, in one place

**The problem.** Until 2026-12-05 every stage of this code assumed C-MAPSS:
14 sensors, a test engine cut off before failure, three operating settings
grouped by k-means, and graphs drawn for C-MAPSS's sensors. A second dataset,
N-CMAPSS, breaks each of those assumptions. Testing the dataset's name in
every stage would scatter that knowledge over many files.

**What this folder does.** It holds one frozen `DatasetSpec` per dataset.
Every later stage asks the spec instead of the name:

| Field | C-MAPSS (`CMAPSS`) | N-CMAPSS (`NCMAPSS`) | Who reads it |
|---|---|---|---|
| `subsets` | FD001 to FD004 | DS01 to DS07, DS08a to DS08e | `config.py`, `scripts/train.py`, the playground |
| `default_subset` | FD001 | DS01 | `scripts/train.py`, the playground |
| `sensor_sets` | `paper`, `common` (A-44) | `ncmapss` (A-47) | `config.py` |
| `graphs` | all seven | `complete`, `correlation` (A-47) | `config.py`, `data/pipeline` |
| `normalizations` | three | `zscore`, `minmax_global` (A-49) | `config.py` |
| `test_windows` | `last` (A-23) | `all` (A-49) | `data/pipeline`, `scripts/train.py` |
| `single_condition` | False | True (A-49) | `data/pipeline` |
| `source` | Saxena et al. (2008); Wen et al. (2026), Table 5 | Arias Chao et al. (2021) | the playground |

The first entry of each tuple is the dataset's default.

**Functions.**

- `dataset_spec(key)` returns the spec for `"cmapss"` or `"ncmapss"` and raises
  on any other name.
- `dataset_of_subset(subset)` returns the key of the dataset a subset belongs
  to, for example `"ncmapss"` for `"DS04"`. A run's configuration never stores
  the dataset: `PreprocessingConfig.dataset` is derived from the subset, so an
  old run's digest is unchanged and a run cannot name a subset of one dataset
  and the dataset of another.

**Why the N-CMAPSS fields are what they are.** Each one is a choice, written
up with its sources:

- The 18 inputs and the two graphs
  ([assumption A-47](../../../../docs/assumptions/A-47.md)).
- One row per flight ([assumption A-48](../../../../docs/assumptions/A-48.md)).
- Every test window scored, and one operating condition
  ([assumption A-49](../../../../docs/assumptions/A-49.md)).

**Adding a dataset.** Add a `DatasetSpec` here, its sensor set in
[`sensors`](../sensors/README.md), its reader beside
[`ncmapss`](../ncmapss/README.md), and one branch in `_load` of
[`pipeline`](../pipeline/README.md). The import-time checks at the end of
`__init__.py` refuse a spec whose default subset is not among its subsets, or
two datasets that share a subset name.
