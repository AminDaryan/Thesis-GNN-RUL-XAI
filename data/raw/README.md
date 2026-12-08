# Raw data directory

Put the official NASA C-MAPSS files here. For the FD001 sub-dataset you need
exactly three files:

```
data/raw/train_FD001.txt
data/raw/test_FD001.txt
data/raw/RUL_FD001.txt
```

The files are **not** included in this repository. NASA distributes them under
its own terms, and a research repository should point to the original source
rather than redistribute a copy that may drift out of date.

## Where to download them

1. Open the NASA Prognostics Center of Excellence data repository:
   <https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/>
2. Download **Turbofan Engine Degradation Simulation Data Set**.
3. Copy the files into this directory.
4. Check them:

   ```bash
   python scripts/prepare_data.py --check
   ```

   This reports which files are present, which are missing, and whether the
   ones present have the row and engine counts of the files NASA distributes
   (20 631 training rows over 100 engines, and 100 test engines, for FD001).
   The paper's Table 5 (Wen et al., 2026, page 7) prints the same engine
   counts. NASA's own readme prints FD004's two the other way round (248
   training engines, 249 test engines, where the files hold 249 and 248), and
   none of the papers held in `docs/references/` prints the row counts.
   (Corrected 2026-10-02: this called the counts "published for the official
   release"; found when the cited papers were collected into
   `docs/references/` and checked against the places that cite them.)

All four sub-datasets (FD001 to FD004) can live here together. Only the three
files for the sub-dataset named in the configuration are read on any one run.

## N-CMAPSS (2021)

N-CMAPSS is a second, larger NASA dataset (Arias Chao et al., 2021). Its files
go into a folder of their own, `data/raw/ncmapss/`, one `.h5` file per
sub-dataset, under the names NASA gives them, for example:

```
data/raw/ncmapss/N-CMAPSS_DS01-005.h5
```

1. Download the zip "Turbofan Engine Degradation Simulation Data Set 2",
   entry 17 of the NASA Prognostics Center of Excellence repository (the page
   above):
   <https://phm-datasets.s3.amazonaws.com/NASA/17.+Turbofan+Engine+Degradation+Simulation+Data+Set+2.zip>
2. Unpack it and copy the `.h5` files of the sub-datasets you need into
   `data/raw/ncmapss/`. Any other folder under `data/raw/` works too, such as
   the zip's own `N-MAPSS Dataset/`, because the reader searches every folder
   under `data/raw/`. Keep one file per sub-dataset; the reader stops if it
   finds two.
3. The reader needs `h5py`, which `pip install -e .` installs. If a job still
   says it is missing, it names the Python it runs in; install `h5py` into
   that one: `"<that python>" -m pip install h5py`.
4. Check it:

   ```bash
   python scripts/prepare_data.py --check --subset DS01
   ```

The first run on a file reduces it to one row per flight and writes the
result to `data/processed/ncmapss/`; later runs read that copy as long as the
`.h5` file is unchanged ([`data/ncmapss`](../../src/thesis_gnn_rul_xai/data/ncmapss/README.md)).
The engine count is compared with Table 2 of Arias Chao et al. (2021) then.

## Battery cells (2021)

The simulated graphite/NMC811 cells of Dubarry and Beck (2021) are one record
of six files, 1.74 GB: <https://data.mendeley.com/datasets/pb5xpv8z5r/1>
(CC BY 4.0). The site refuses downloads by a script, so fetch them in a
browser. Put them into `data/raw/battery/`, or leave them where they are and
name their folder once:

```bash
python scripts/prepare_data.py --run --subset NMC811 --data-dir "<that folder>"
```

The first run checks the files against the checksums the record publishes and
writes the prepared tables to `data/processed/battery/`. Later runs read those
tables and do not need the files
([`data/battery`](../../src/thesis_gnn_rul_xai/data/battery/README.md)).

## Keeping the dataset somewhere else

If you would rather keep a single copy of the dataset elsewhere, leave this
directory empty and point the script at it instead:

```bash
python scripts/prepare_data.py --run --data-dir /path/to/CMAPSSData
```

The same applies to `run_preprocessing(config, data_dir=...)` in Python.

> **There is no substitute for the real files.** This project does not
> generate stand-in data, on purpose. A pipeline that appears to work on
> invented signals tells you nothing about whether it works on engines, and a
> number computed from invented signals is not a result. If the files are
> missing, every command and every test says so and points at the download.

## Do not edit these files

Nothing in this project ever writes to this directory. Keeping the raw files
untouched means the original measurements can always be recovered, and any
result can be traced back to them.
