# `battery` — simulated battery cells, read as one row per check-up

**The problem.** Dubarry and Beck (2021) simulated how the slow-charge curve of
a graphite/NMC811 cell changes as the cell loses lithium, positive electrode
and negative electrode. One file lists 142,216 ageing paths. Three more hold
705,688 charge curves. Each path says which curve the cell has at each
check-up, and which losses caused it. This folder turns that into the table
the pipeline reads, and keeps the losses apart as the answer key.

## What `load_battery_subset(subset, data_dir=..., cache_dir=...)` does

1. **Reads the prepared tables** from `data/processed/battery/` when they were
   made by the same recipe. The raw files are then not needed.
2. Otherwise it **prepares them**, once, in a few minutes:
   - checks each raw file against the checksum its record publishes;
   - reduces every curve to the charge per 10 mV, and that to 14 voltage
     ranges ([A-54](../../../../docs/assumptions/A-54.md));
   - checks that the published losses follow the simulation's equations;
   - picks the cells and splits them
     ([A-57](../../../../docs/assumptions/A-57.md));
   - works out the labels ([A-55](../../../../docs/assumptions/A-55.md)) and
     the answer key ([A-58](../../../../docs/assumptions/A-58.md)).
3. **Returns a `BatteryData`**: `train`, `test` and `test_rul` as for C-MAPSS,
   plus the answer key. Nothing in the pipeline reads the answer key.
   `train` and `test` also hold LLI, LAMPE and LAMNE at each check-up, which
   `cell_losses` works out from the cell's eight parameters. They equal the
   published values to rounding. A run reads these three
   ([A-59](../../../../docs/assumptions/A-59.md)) or the 14 ranges, never both.

A cell's number is its path's number in the published file.

## The answer key

| Field | What it holds |
|---|---|
| `losses` | the losses and the capacity loss of the simulated curve nearest to each check-up |
| `cells` | each cell's life, and how many cycles longer it would live with one cause switched off |
| `shifts` | how much charge each cause moved into or out of each range since the cell was fresh |
| `curves` | the charge per 10 mV at each check-up, for drawing |

**What ended a life.** `losses_over_time` holds the simulation's equations.
One cause at a time is set to zero, and the life is worked out again. The
cause whose absence adds the most cycles ended the life. It is called clear
when it adds at least 50 cycles and at least twice as many as the next cause.

**What moved a range.** The range's charge is read with every combination of
the three causes on or off, and the change since the fresh cell is shared by
their Shapley values.

Both need the curve at losses that lie between the simulated ones. `_LocalMap`
fits a plane through the 12 nearest curves. Leaving out known points shows a
typical error of 0.02 % of the capacity, and 0.12 % in the worst 1 %.
