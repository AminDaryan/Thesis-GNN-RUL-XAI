# Written 2026-11-30T01:42:13Z, before any result of the recurrent-stage runs was read

The two lstm runs (best pass restored) finished at 01:36 and 01:39 UTC; their
results.csv files have not been opened or printed.

Measured on the training windows' most recent readings (z-scored, FD001,
seed 42's split): the graph layers see each group of identical rows only as
the sum of its readings (finding F-18; A-43's exploratory paragraph). Pearson
correlation with the label capped at 125:

- fan group, paper's set   P15+Nf+NRf+BPR  -0.7252
- fan group, usual set     Nf+NRf+BPR      -0.7555
- core group, paper's set  Nc+W31          +0.2724
- core group, usual set    NRc+Nc+W31      -0.0181

Expectation: a learned stage gives each sensor its own network before the
graph layers, so it is not bound by these sums. If the core group's sum is
what costs the usual set under the last-reading stage, the usual set's
difference from the paper's set should be more favourable with the recurrent
stage than with the last-reading stage (whose difference is -0.192). With
five seeds this comparison has little power; it is recorded so that whatever
it shows is not read as a prediction after the fact.

# Added 2026-11-30T01:48:58Z, before the check of NRc's wiring had started training

Result of the expectation above, read at 01:44 UTC: the recurrent stage's
difference (usual minus paper) is +0.064 (p 0.88), against -0.192 for the
last reading. The expectation is not borne out; with five seeds neither
difference is resolved.

Expectation for the check (NRc also joined to T24). That connection gives NRc
a row of its own, so the core group goes back to Nc and W31, as in the
paper's graph, while P15 stays out of the fan group. If what moved the
explanations of the default network is which sensors share a group, then in
the check's default network:

- the mean size of the Shapley values of Nc and W31 should move back toward
  the paper set's (8.10 and 7.09 cycles), away from the usual set's (6.17 and
  6.06);
- those of Nf, NRf and BPR should stay near the usual set's (6.61, 6.45, 5.58)
  rather than return to the paper set's (4.80, 4.68, 4.06).

If neither moves, the grouping is not what moved them.
