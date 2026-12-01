# Written 2026-11-30T10:27Z, before the replication below was started

Of the sixteen configurations, the window summary is the only one where the
usual set's test RMSE is lower on all five seeds: common minus paper,
-0.843 cycles, per seed -0.740, -1.339, -0.107, -0.393, -1.635, standard
deviation 0.638, paired p = 0.042, not below the family's bar 0.05 / 16. The
resampled-engines interval is -2.76 to +0.80.

The hypothesis it suggests, that with the window summary the usual set gives a
lower test RMSE than the paper's set, was formed from those five seeds, so
they cannot test it; and a difference picked as the largest of sixteen is
likely to overstate the true one.

Test, fixed now:

- Train both sets with the window summary on twenty new seeds, 47 to 66
  (`--config` a copy of `config/fd001.yaml` with `seed: 47`, `--seeds 20`,
  `--temporal window_summary`), from the same copy of the code as the
  study's other runs, two threads each.
- Compare test RMSE seed by seed, usual minus paper: one comparison, a
  two-sided paired t-test at the level 0.05. Seeds 42 to 46 are not pooled in.
- If the true difference and spread were those observed, twenty seeds would
  find it with probability 1.00; if the true difference were half, 0.80
  (`analysis/scripts/seeds_needed.py`'s power function, noncentral t).
- Reported beside it, not tested: the 95 % interval of the mean difference,
  how many seeds are lower, and the resampled-engines interval (20,000 draws of
  the 100 test engines, generator seed 0), which the new seeds cannot narrow
  because they score the same 100 engines.
