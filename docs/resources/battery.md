# Battery cell dataset (2021)

An explanation can only be tested where the right answer is known. The engine
datasets give part of one: C-MAPSS never says which part wore out, and in
N-CMAPSS the same four sensors react most whichever part wears. This dataset
was added on 2026-12-08 because it knows more. Dubarry and Beck (2021)
simulated lithium-ion cells and imposed three losses on each one. Every loss
changes the cell's charge curve in its own way, and the simulation says which
one ended each cell's life.

## What ages in a cell

A lithium-ion cell stores charge by moving lithium between two electrodes.
The simulated cell has a graphite negative electrode and a positive electrode
of NMC811, a layered oxide rich in nickel. Three losses shrink it (Dubarry and
Beck, 2021):

| Loss | What it means | What it costs at first |
|---|---|---|
| Lithium | lithium is trapped in side reactions | about 1.1 % of the capacity per 1 % lost |
| Positive electrode | part of it no longer takes part | almost nothing up to 10 %, then about 1.2 % per 1 % |
| Negative electrode | part of it no longer takes part | about 1 % in all; beyond that, lithium plates onto what is left |

The last column was measured on the simulated curves on 2026-12-08. It is why
the cells are a good test. Two of the three losses hide from the capacity at
first but already show in the curve.

**Plating.** When the negative electrode is too small, lithium settles on it
as metal. Part of that lithium comes back, part stays lost. So a shrinking
negative electrode ends a cell's life mostly through lithium.

## What the files hold

The record holds 705,688 simulated charge curves, one for each combination of
the three losses, and 142,216 ageing paths. A path says which curve the cell
has at each check-up, up to 3,000 cycles. Every curve is a slow charge over 25
hours at room temperature. There is no current, no temperature and no
measurement noise.

## How this project reads the cells

1. **Cells.** Paths that cannot happen, paths that look alike up to their end
   of life, and cells with too few check-ups are left out. Of 142,216 paths,
   6,636 different cells remain in the two sets: 5,937 for training and 699 for
   the test. The test cells age at rates no training cell has
   ([assumption A-57](../assumptions/A-57.md)).
2. **Inputs.** The dataset's readme files name three quantities that produce
   the capacity loss: LLI (lithium), LAMPE (positive electrode) and LAMNE
   (negative electrode). Each has its own LSTM and is one graph node
   ([assumption A-59](../assumptions/A-59.md)).
3. **Graph.** LAMNE is joined to the other two, as in the simulation's
   equations for lithium plating ([assumption A-60](../assumptions/A-60.md)).
4. **Label.** A life ends at 20 % lost capacity. The network sees three
   check-ups, 200 cycles apart, and predicts the cycles left
   ([assumption A-55](../assumptions/A-55.md)).
5. **Answer key.** What ended each life never reaches the network. One loss at
   a time is switched off in the simulation, and the one whose absence adds the
   most cycles is the cause ([assumption A-58](../assumptions/A-58.md)).

## What came out: three losses as nodes

Measured on 2026-12-08 with five seeds. The errors are in cycles, and no
network can be better than 74 on these test cells.

| Network | Test RMSE | R² |
|---|---|---|
| ESTGNN, plating graph | 81.7 ± 1.1 | 0.930 |
| Without graph layers | 80.4 ± 1.6 | 0.933 |
| ESTGNN, all three nodes joined | 90.4 ± 0.4 | 0.915 |
| Gradient boosting on the same 9 numbers | 112.9 ± 2.9 | |

The plating graph does not lower the error. Joining all three nodes raises it
clearly, as expected: all nodes then carry the same number.

How often the node that takes the most off the prediction is the true cause, at
each cell's last window:

| What ended the life | Test cells | Shapley values | Walks | No network: the loss largest for its average |
|---|---|---|---|---|
| Lithium | 317 | 100 % | 100 % | 80 % |
| Positive electrode | 224 | 100 % | 100 % | 95 % |
| Negative electrode | 49 | 0 % | 0 % | 6 % |

1. **Lithium and positive electrode: the explanations follow the physics,** in
   every seed. The blamed loss takes 326 and 355 cycles off the prediction,
   the other two almost nothing.
2. **Negative electrode: they blame the lithium.** A shrinking negative
   electrode ends a life through lithium that plates onto it, and LLI counts
   that lithium. The network reads the loss from LLI. So the explanation gives
   the nearest cause and not the first one in the chain.
3. **The network does react to the first cause.** With the negative electrode's
   loss switched off in the simulation, its prediction rises most in 88 % of
   those cells. Only the question asked of it was different.
4. **The connection does not show the plating.** What passes between LLI and
   LAMNE is barely larger in cells with plated lithium (area under the curve
   0.60; 0.5 is chance).
5. **Early in life it is harder.** At the first window Shapley values find
   lithium in 50 % and the positive electrode in 100 % of the cells, walks in
   88 % and 100 %.

## The first design: 14 voltage ranges

Until then the inputs were the charge a cell stores in 14 voltage ranges
([assumption A-54](../assumptions/A-54.md)), joined in a chain
([assumption A-56](../assumptions/A-56.md)). Fourteen was the paper's number of
sensors, not the battery's. The rest of this section describes those runs.

### What an explanation is checked against

For each loss, the ranges it moves most, worked out from the training cells
before any network was explained. The number is the size of the shift at a
cell's last check-up, in spreads of the training check-ups:

| What ended the life | Ranges it moves most (lower border, V) |
|---|---|
| Lithium | 3.62 (2.6), 3.56 (2.5), 3.41 (2.4), 3.93 (2.0), 3.48 (1.7) |
| Positive electrode | 3.48 (3.1), 3.67 (2.5), 3.72 (2.5), 3.98 (1.9), 3.93 (1.8) |
| Negative electrode | 3.41 (2.1), 4.06 (1.9), 2.75 (1.8), 3.56 (1.7), 3.62 (1.5) |

The orders differ. The one for the positive electrode runs nearly opposite to
the one for the negative electrode (rank correlation −0.68). The negative
electrode's order shares three ranges with lithium's, because it acts through
lost lithium.

### What came out

Measured on 2026-12-08 with five seeds. The errors are in cycles, and no
network can be better than 74 on these test cells.

| Model | Test RMSE | R² |
|---|---|---|
| ESTGNN | 91.2 ± 2.7 | 0.913 |
| The same network without graph layers | 89.0 ± 1.6 | 0.917 |
| Gradient boosting on the same 42 numbers | 117.3 ± 1.9 | |
| Gradient boosting on the capacity alone | 138.3 ± 1.6 | |

**The graph does not help.** Seed by seed, ESTGNN is 2.2 cycles worse. Five
seeds cannot tell that from chance (paired t-test, p = 0.13).

How often the true cause is found, with the three causes counted equally.
Guessing gives 33 %:

| Who names the cause | At the last window | At the first window |
|---|---|---|
| ESTGNN, when one cause is taken out of its input | 92 % | 87 % |
| No network: the loss that cost the most capacity so far | 95 % | 74 % |
| ESTGNN's Shapley values | 46 % | |
| ESTGNN's walks, by starting range | 45 % | |
| No network: how far each range is from its average | 56 % | |
| Untrained network, Shapley values | 40 % | |
| Untrained network, walks | 29 % | |

1. **Early in life the network knows more than the capacity.** It finds a
   failing positive electrode in 88 % of those cells, the capacity in 42 %.
   At the end of life the capacity alone is enough, so the 92 % there proves
   little.
2. **The rankings of the ranges do not show the cause.** Shapley values and
   walks do worse than a ranking that uses no network. They almost never point
   to the negative electrode (6 % and 4 %).
3. **The networks agree with each other.** In all five seeds the range from
   3.62 V is among the top five, whatever ended the life, and the one from
   3.72 V nearly always. So the rankings show which ranges the network reads
   for every cell, not what is wrong with one.
4. **The connections do not follow the charge.** Their ranking does not agree
   with the charge that crossed each border (rank correlations −0.53 to 0.04).

## What a result here does not show

- **The cells are simulated.** An explanation that passes follows the cause the
  simulation imposed. Real cells may behave differently. The authors
  say their paths may be broader than real life allows.
- **The three losses are not measured.** In a real cell they are estimated from
  a slow charge curve, with an error these inputs do not have.
- **The graph is small.** Two connections, both from one mechanism.
- **The lithium label is a model's bookkeeping.** For layered oxides such as
  NMC811, models of this kind get the curve right but overstate the lithium
  loss (Dubarry et al., 2023). That matters for statements about real cells.

## References

- Dubarry, M., & Beck, D. (2021). Analysis of synthetic voltage vs. capacity
  datasets for big data Li-ion diagnosis and prognosis. *Energies*, *14*(9),
  2371. https://doi.org/10.3390/en14092371
- Dubarry, M., Agrawal, V., Hüske, M., & Kuipers, M. (2023). Accurate LLI and
  LAMPE estimation using the mechanistic modeling approach with layered oxides.
  *Journal of The Electrochemical Society*, *170*(7), 070503.
  https://doi.org/10.1149/1945-7111/ace21c
