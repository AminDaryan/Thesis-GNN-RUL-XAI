# Written 2026-11-30T16:40Z, before the replication below was started

All sixteen configurations have now finished with both sets. Of them, the
recurrent stage trained by the paper's procedure (`--temporal lstm` with every
training engine, 200 passes and the final weights) has the largest set
difference in test RMSE: usual minus paper, -1.294 cycles, per seed +0.179,
-2.630, -1.858, -0.616, -1.545, standard deviation 1.095, paired p = 0.057,
not below the family's bar 0.05 / 16. The usual set is lower on four seeds of
five. The resampled-engines interval is -3.03 to +0.38. It is also the one
configuration whose published counterpart is the paper's headline row.

The hypothesis it suggests, that with the recurrent stage under the paper's
procedure the usual set gives a lower test RMSE than the paper's set, was
formed from those five seeds, so they cannot test it; and it was picked as the
largest of sixteen after all sixteen had been read, so it is likely to
overstate the true one.

Test, fixed now:

- Train both sets with the recurrent stage under the paper's procedure on
  twenty new seeds, 47 to 66, as four runs of five seeds for each set
  (`--config` a copy of the study's `configs/fd001_all_engines.yaml` with
  `seed:` 47, 52, 57 and 62, `--seeds 5`, `--temporal lstm`), from the same
  copy of the code as the study's other runs, one thread each.
- Compare test RMSE seed by seed, usual minus paper: one two-sided paired
  t-test. This is the second difference picked for a replication from the same
  sixteen configurations, so the two replications are judged together, each at
  0.05 / 2 = 0.025. The first one's plan fixed 0.05 for its single test; its
  p = 0.0000011 clears 0.025 as well. Seeds 42 to 46 are not pooled in.
- If the true difference and spread were those observed, twenty seeds at 0.025
  would find it with probability 1.00; if the true difference were half, 0.59
  (`analysis/scripts/seeds_needed.py`'s power function, noncentral t).
- Reported beside it, not tested: the 95 % interval of the mean difference,
  how many seeds are lower, the resampled-engines interval (20,000 draws of the
  100 test engines, generator seed 0), which the new seeds cannot narrow
  because they score the same 100 engines, and each set's mean and standard
  deviation over the twenty seeds.
