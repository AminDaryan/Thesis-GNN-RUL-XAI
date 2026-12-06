# Alternatives that were not used, and why

A reader who knows the field will ask why this thesis works on C-MAPSS FD001
rather than on N-CMAPSS or a bearing dataset, why it explains its network with
Shapley values, occlusion and GNN-LRP rather than with GNNExplainer or
Integrated Gradients, and why it neither confirms its explanations with
physics nor tests for causes between sensors. Each of these was proposed at
some point, by the thesis Exposé of 14 July 2026, by the author or by a
supervisor, and each was set aside after a check. Until now the reasons were
spread over the explainers' page, the assumptions log, the findings, and
analyses kept outside this repository. This page gathers them: for every idea,
when it came up, what was decided, and why, with the source of each reason.

**How to read an entry.** The decision comes first, then the reasons. Each
reason is one of four kinds, and the text says which:

- a published work, cited by author and year and listed under
  [References](#references) at the end;
- a measurement in this repository, pointed to its finding or assumption, such
  as "(finding F-26)";
- a check made outside this repository, dated and marked "outside this
  repository": it is not a finding and cannot be rerun from here;
- this project's own reasoning, marked "this project's reading".

**What is not here.** Choices made inside the re-implementation where Wen et
al. (2026) are silent, such as the label ceiling, the rescaling of the
readings or the window, are entries of the
[assumptions log](assumptions/README.md), each with the alternatives it
weighed. Ideas that were raised and never decided either way are not listed.

## At a glance

| Idea | Came up | Decision |
|---|---|---|
| [A bearing dataset: XJTU-SY or PRONOSTIA](#a-bearing-dataset-xjtu-sy-or-pronostia) | 2026-07-05; again 2026-12-01 | Not used |
| [N-CMAPSS](#n-cmapss) | 2026-11-14; again 2026-12-01 | Added to the code on 2026-12-05; no run yet |
| [The two battery files on Kaggle](#the-two-battery-files-on-kaggle) | 2026-11-12; again 2026-12-01 | Not used |
| [The battery data of physics-informed networks](#the-battery-data-of-physics-informed-networks) | 2026-12-01 | Not used |
| [A graph learned with the network](#a-graph-learned-with-the-network) | Exposé, 2026-07-14 | Not built; no reason recorded |
| [GNNExplainer and PGExplainer](#gnnexplainer-and-pgexplainer) | Exposé, 2026-07-14 | Replaced by GNN-LRP |
| [Integrated Gradients](#integrated-gradients) | Exposé, 2026-07-14 | Not built; no reason recorded |
| [Fidelity+ and Fidelity−](#fidelity-and-fidelity) | Exposé, 2026-07-14 | Replaced by removal checks |
| [Physics that confirms the explanations](#physics-that-confirms-the-explanations) | 2026-10-27 | Plausibility only |
| [Formulas that confirm a battery network's explanations](#formulas-that-confirm-a-battery-networks-explanations) | 2026-12-01 | Not on these files |
| [A physics term in the training loss](#a-physics-term-in-the-training-loss) | 2026-12-01 | Not used |
| [A physics-based engine model as extra inputs](#a-physics-based-engine-model-as-extra-inputs) | 2026-12-01 | Not used |
| [SINDy, equations found in the data](#sindy-equations-found-in-the-data) | 2026-12-01 | Not used |
| [A graph whose weights are a formula's coefficients](#a-graph-whose-weights-are-a-formulas-coefficients) | 2026-11-12 | Not used |
| [Granger causality between sensors](#granger-causality-between-sensors) | 2026-11-16 | Not used |
| [The moment degradation starts](#the-moment-degradation-starts) | 2026-11-14 | Cannot be claimed from C-MAPSS |
| [DVGTformer or another architecture](#dvgtformer-or-another-architecture) | 2026-08-08; again 2026-11-12 | ESTGNN kept |
| [A graph step in every cycle, or one memory over the whole life](#a-graph-step-in-every-cycle-or-one-memory-over-the-whole-life) | 2026-11-12 | ESTGNN's order kept |
| [A TCN in place of each sensor's LSTM](#a-tcn-in-place-of-each-sensors-lstm) | 2026-11-14 | Kept as an option |
| [The usual fourteen sensors](#the-usual-fourteen-sensors) | 2026-09-28; again 2026-11-29 | Kept as an option |
| [All 100 engines for 20 passes](#all-100-engines-for-20-passes) | 2026-11-14 | Recorded; default unchanged |
| [Gradient boosting, the most accurate model here](#gradient-boosting-the-most-accurate-model-here) | 2026-10-03; again 2026-11-14 | Baseline only |
| [Streamlit or React for this website](#streamlit-or-react-for-this-website) | 2026-10-16; again 2026-11-14 | Not used |

## Datasets

### A bearing dataset: XJTU-SY or PRONOSTIA

**Came up** in the author's notes of 5 July 2026, as a dataset closer to the
author's own experience. The Exposé nine days later chose C-MAPSS FD001, and
the notes do not say why. On 2026-12-01 the author asked about two bearing
datasets, XJTU-SY and PRONOSTIA, the second being the data of the IEEE PHM
2012 challenge.

**Decision.** Not used.

**Why.**

- **Too few sensors for a sensor graph.** XJTU-SY measures each bearing with
  two accelerometers, according to the data's own repository, which asks users
  to cite B. Wang et al. (2020). A graph of two sensors has one connection, so
  an explanation by walks through it has nothing to choose between. Graph
  networks published on these data build their nodes from something else:
  Li et al. (2021) make nine statistics of the vibration signal the nodes of
  a graph for PRONOSTIA, joined where their correlation exceeds 0.75. Such a
  graph has no physical layout that an explanation could be checked against
  (this project's reading).
- **PRONOSTIA's end of life is a threshold on its own input.** "The useful life
  of a bearing is considered to end when the amplitude of the vibration signal
  exceeds 20g" (Tefera et al., 2025, Section 3.2). A network that predicts the
  time to that threshold from the same signal, and an explanation that points
  at the signal's amplitude, agree by construction (this project's reading).
- **The failed part is unknown.** For PRONOSTIA "little is known about ...
  whether it involves balls, inner or outer races, or cages" (Tefera et al.,
  2025, Section 3.2), so the frequencies at which each kind of fault rings,
  which an explanation could have been checked against, are not fixed. For
  XJTU-SY the failed part of each bearing was not checked: the repository does
  not give it, and B. Wang et al. (2020) was not read.

### N-CMAPSS

**Came up** on 2026-11-14, when the author asked whether to add it, and again
on 2026-12-01, with the claim that its recorded health parameters turn the
evaluation of explanations into a quantitative test.

**Decision.** Reversed by the author on 2026-12-05: the code now reads
N-CMAPSS as a second dataset, chosen in the playground or with
`scripts/train.py --subset DS01`, with the health parameters kept out of the
network's inputs as the answer key ([the N-CMAPSS page](resources/ncmapss.md);
assumptions A-47 to A-49). No network has been trained on it yet, and the
test at the end of this entry has not been run. Until that date the decision
was "not in this thesis", for the reasons below; the first three still say
what such a test can and cannot show, and the fourth no longer holds.

**What it offers.** N-CMAPSS simulates run-to-failure engines under real flight
conditions and stores, beside the sensors, the health parameters that drive
each engine's degradation, and a flag, `hs`, that switches when the abnormal
part of the degradation begins (Arias Chao et al., 2021). C-MAPSS releases
neither: its files hold the engine number, the cycle, three operating settings
and 21 sensors (NASA PCoE, 2008).

**Why not.**

- **The health parameters name the worn module, not the sensors the network
  should use.** Each subset wears named modules, for example the high-pressure
  turbine's efficiency in DS01, the fan in DS04, the high-pressure compressor in
  DS05 and the low-pressure turbine in DS07 (Arias Chao et al., 2021, Table 2).
  Which sensors should then carry a prediction is an expectation that has to be
  written down before training. An explanation that matches it afterwards is
  plausible, which is not the same as describing what the network computes
  (this project's reading).
- **Two published uses make such a test circular.** Arias Chao et al. (2022,
  Section 3.2) give the health parameters, estimated from a model of the
  engine, to the network as inputs; an explanation that ranks them first then
  reports its own inputs. Forest et al. (2025, Section 4.2) hold the
  remaining-life label constant until the flag `hs` switches; an explanation
  that bends at that cycle then reports the label (this project's reading of
  both).
- **The flag marks abnormal wear, not the start of wear.** Wear runs from the
  first flight, and "the transition from normal to abnormal degradation is
  smooth" (Arias Chao et al., 2021, Section 3.4.2), so a bend in an
  explanation need not sit at the flagged cycle.
- **The code was built for FD001** (no longer true since 2026-12-05). The fourteen sensors, the hand-drawn graph
  and the file reader follow C-MAPSS's layout (the pages of
  [the sensors](../src/thesis_gnn_rul_xai/data/sensors/README.md) and
  [the graph](../src/thesis_gnn_rul_xai/graph/README.md)). N-CMAPSS measures
  other signals as well, among them the fuel flow `Wf` and the pressures `P40`
  and `P50` (Arias Chao et al., 2021, Table 5), for which the paper's graph has
  no rows (Wen et al., 2026, Table 3).

**What a later study could test.** Whether the explanations move when the worn
module changes, across DS01, DS04, DS05 and DS07, with the expected sensors
written down before training, a label that does not use the flag, and a
ranking that uses no network as the baseline to beat (this project's reading).

### The two battery files on Kaggle

**Came up** on 2026-11-12, when the author asked whether formulas of battery
ageing could supply the connections of a physically accurate, explainable graph
network on two battery files from Kaggle, and again on 2026-12-01.

**Decision.** No graph network on either file.

**Why.**

- **The synthetic file has no real cells behind it.** Its page calls it "a
  synthetic benchmark dataset explicitly generated to mirror the complex
  multi-variate degradation curves of real-world lithium-ion batteries" and
  names no generator, model or source data (Ihab, 2026). Physics found in it
  would be the generator's.
- **The other file's remaining life is not a time to failure.** It holds
  fourteen cells of one type, cycled under one condition at the Hawaii Natural
  Energy Institute (Devie et al., 2018; Viñuales, 2022). Its remaining life is
  each cell's last recorded cycle minus the current one, and the tests were
  stopped by plan, so every cell ends between cycles 1,103 and 1,134; the cycle
  number alone predicts it, on cells it has not seen, with a root-mean-square
  error of 7.7 cycles (a check of 2026-11-12, outside this repository).
- **Its seven columns are nearly one signal.** One principal component holds
  94 % of their variance (the same check), so a ranking among them says little.
- **Neither file has an arrangement of sensors.** Each row summarises one cycle
  of one cell or pack in a few numbers (Ihab, 2026; Viñuales, 2022), so there
  is no layout of sensors for graph layers to follow (this project's reading).

### The battery data of physics-informed networks

**Came up** on 2026-12-01: does a dataset exist on which physics-informed
networks, networks trained to obey an equation as well as the data, predict
remaining life, and should the thesis move to it?

**Decision.** No move.

**Why.**

- **The best-known work estimates health, not remaining life.** F. Wang et al.
  (2024) train a physics-informed network on four sets of battery data, one of
  them the MIT set, to predict the state of health, the capacity relative to
  the start. The equation of degradation in their loss is itself learned with
  the network (F. Wang et al., 2024, Eqs. 6 to 9).
- **Its accuracy there is close to a plain network's.** On the MIT set the
  root-mean-square error of its state of health is 0.0074, against 0.0075 for
  a convolutional network (F. Wang et al., 2024, Table 2); the paper reports no
  run on that set without the physics term.
- **Cell data have no sensor graph.** Each cell enters as sixteen features taken
  from the end of each charge, and its cycle number (F. Wang et al., 2024), not
  as sensors with a physical arrangement.
- **A physics term in the loss builds agreement in**, as the entry
  [A physics term in the training loss](#a-physics-term-in-the-training-loss)
  explains.

## What the Exposé planned and the thesis does not do

### A graph learned with the network

**Came up** in the Exposé of 14 July 2026, which planned a graph defined
beforehand and "one in which the adjacency is learned jointly with the
prediction model", because "graph-level explanations are only informative when
the structure is not fully hard-coded".

**Decision.** Not built. The project re-implements ESTGNN, whose graph is drawn
by hand (Wen et al., 2026, Table 3), and tests that graph against a graph of
the most strongly correlated sensor pairs and against random graphs instead
(assumptions A-27 and A-41).

**Why.** No reason was recorded beyond the choice of ESTGNN as the network to
re-implement.

### GNNExplainer and PGExplainer

**Came up** in the Exposé, as the two graph explainers to compare, with their
objective "adapted to the regression setting"; studied again in the author's
notes of 21 September 2026.

**Decision.** Not used. The paths through the graph are explained with GNN-LRP,
which divides the network's output into one share per walk, the list of
sensors a contribution passes through, one per graph layer (Schnake et al.,
2022; assumption A-29).

**Why**, as the
[explainers' page](../src/thesis_gnn_rul_xai/explain/README.md#why-this-method-and-not-gnnexplainer-or-pgexplainer)
and assumption A-29 set out in full:

- Both papers state their objective for classifying, as a cross-entropy over
  the classes, and neither mentions regression (Ying et al., 2019; Luo et al.,
  2020).
- Both learn a mask, a number between 0 and 1 for every connection, under
  penalty weights, a learning rate, a number of steps and, for PGExplainer, a
  temperature schedule that no source fixes for this network. A replication of
  PGExplainer could not reproduce its results from the paper alone and found
  them to depend strongly on exactly these settings (Holdijk et al., 2021).
- Both start from a random mask in their usual code, and GNNExplainer's paper
  says its optimisation problem is not convex (Ying et al., 2019), so two runs
  on the same window need not agree.
- Both need the network to accept a weakened graph for every window, which
  ESTGNN, with one fixed graph, does not; and both force a choice between
  weakening the raw graph and rescaling it again, which changes the rest of the
  row, or weakening the rescaled graph, which the network never saw in
  training.
- The only comparison found that includes GNN-LRP and was not run by the
  authors of GNN-LRP, GNNExplainer or PGExplainer tests classification only
  (Yuan et al., 2023, pp. 10–11), so it does not settle the question for a
  network that predicts a number.

### Integrated Gradients

**Came up** in the Exposé, as the second method beside SHAP that attributes a
prediction to single sensors (Sundararajan et al., 2017).

**Decision.** Not built.

**Why.** No reason was recorded, and no comparison was run. Attributions to
single sensors come instead from exact Shapley values, computed over all
16,384 subsets of the fourteen sensors, and from occlusion, which replaces one
sensor's input by its average training window and records the change
(assumption A-20; the
[explainers' page](../src/thesis_gnn_rul_xai/explain/README.md)).

### Fidelity+ and Fidelity−

**Came up** in the Exposé, as the measures of faithfulness of its second
research question, "evaluated at matched explanation sparsity".

**Decision.** Not used as defined. Faithfulness is checked instead with the
GNN-LRP authors' own test, run on this network by cutting sensors' connections
(assumption A-33), and by removing single connections from the graph
(assumption A-30).

**Why.** As the survey this project holds defines them, both measures record how
far the network's probability for the category it predicted falls, once when
the parts an explanation marks as important are removed and once when only
they are kept (Yuan et al., 2023, pp. 11–12). This network predicts a number of
cycles and has no category. No form of the two measures for a predicted number
was tried.

## Checking explanations against physics

### Physics that confirms the explanations

**Came up** on 2026-10-27, when a supervisor asked for physical explanations
that can confirm what the explanation methods tell the user.

**Decision.** Physics is used to discuss whether an explanation is plausible,
never as proof that it is right.

**Why.**

- **No published C-MAPSS study tests an explanation against physics.** A search
  on 2026-10-27 found explanations of C-MAPSS models discussed against physics
  only after the fact. ESTGNN's own discussion calls the shift in its rankings
  "consistent with degradation propagation theory" and names no source for that
  theory (Wen et al., 2026, Section 4.4, p. 13).
- **Agreement with physics does not show faithfulness.** In FD001 a single
  hidden fault, the wear of the high-pressure compressor, drives the drift of
  the sensors (NASA PCoE, 2008; Saxena et al., 2008, Section V), so a ranking
  that follows how far each sensor drifts would agree with physics without any
  network. A match therefore shows that an explanation is plausible, not that
  it describes what the network computes (this project's reading).
- **What is used instead.** Checks on the network itself: the removal checks of
  the entry [Fidelity+ and Fidelity−](#fidelity-and-fidelity), and the
  direction in which each network reads each sensor (assumption A-43).

### Formulas that confirm a battery network's explanations

**Came up** on 2026-12-01: could a graph network trained on a battery file have
its Shapley and GNN-LRP rankings explained by formulas, so that a formula shows
why the top-ranked variable should rank highest?

**Decision.** Not on these files.

**Why.**

- **A formula says how strongly an input acts; a Shapley value also says how
  much the input varies.** For a linear model with independent inputs, an
  input's Shapley value is its weight times its distance from the average input
  (Lundberg & Lee, 2017, Corollary 1). The ranking a formula implies must
  therefore be worked out on the data before training, not read off its
  coefficients.
- **The formula for wear is not the formula for remaining life.** On the
  synthetic file, temperature and depth of discharge carry 97 % of the wear per
  cycle but at most 17 % of what predicts remaining life, which the readings of
  health dominate (a check of 2026-12-01, outside this repository).
- **Choosing the formula after seeing the ranking is circular.** Presenting a
  hypothesis made after the results as if it had been made before is what Kerr
  (1998) calls HARKing.
- **A formula has no walks.** GNN-LRP's shares belong to walks between sensors
  (Schnake et al., 2022); a formula of ageing maps its inputs to one output and
  has no path between inputs that a walk could be compared with (this
  project's reading).

### A physics term in the training loss

**Came up** on 2026-12-01, in the question which features of physics-informed
networks could go into ESTGNN.

**Decision.** Not used.

**Why.**

- **On C-MAPSS the equation is learned, and the gain is small.** Jiang et
  al. (2024) add a learned "hidden physics" term to the loss of an attention
  network; on FD001 its error is 11.27 cycles with the term and 11.47 without.
- **It would make agreement between explanation and physics a product of
  training.** A network trained to obey an equation is expected to give
  explanations that agree with that equation, so the agreement could not
  confirm them (this project's reading).

### A physics-based engine model as extra inputs

**Came up** on 2026-12-01, with the paper of Arias Chao et al. (2022) that the
author brought.

**Decision.** Not used; related work only.

**Why.**

- **FD001 has neither the model nor its parameters.** The paper calibrates a
  performance model of the engine with an unscented Kalman filter, an estimator
  for systems that are not linear, and hands the inferred health parameters,
  with virtual sensors, to the network beside the measured signals (Arias Chao
  et al., 2022, Sections 3.1 and 3.2). FD001's files hold no health parameter
  (NASA PCoE, 2008).
- **Its best result is the one with the true parameters.** Its lowest error,
  4.14 cycles with a convolutional network (Arias Chao et al., 2022, Table 5),
  equals the 4.14 that Table 8 reports for inputs from "a perfect calibration",
  whose values "are therefore ground-truth values" (Section 5.2.2). No run with
  the filter's own estimates is reported (this project's reading of Section 5).
- **An explanation that ranked those inputs first would report the inputs**
  (this project's reading).

### SINDy, equations found in the data

**Came up** on 2026-12-01: has SINDy, which looks for a sparse equation for how
measured quantities change over time (Brunton et al., 2016), been used on
C-MAPSS, and with what results?

**Decision.** Not used.

**Why.**

- **No published use was found.** Eleven web searches and 21 pages read on
  2026-12-01 found no paper applying it to C-MAPSS or N-CMAPSS. The only use
  found is an unreviewed code repository that fits a law of degradation per
  engine with R² = 0.38 and predicts no remaining life (SaulVanCode, n.d.).
- **The quantity that drives FD001's wear is not among its columns.** The
  simulator degrades the high-pressure compressor's efficiency and flow
  (Saxena et al., 2008, Section V), which the files do not contain (NASA PCoE,
  2008). An equation fitted to the sensors would describe how the readings
  drift together, not the wear behind them (this project's reading).

### A graph whose weights are a formula's coefficients

**Came up** on 2026-11-12, as the source of the "physical connections" of a
physically accurate graph network.

**Decision.** Not used.

**Why.**

- **Such a graph is the formula.** If its weights are fixed at a formula's
  coefficients, one graph step computes the formula and nothing is left to
  learn or to explain; if training may change them, they are no longer the
  physical ones (this project's reading). Statistics knows the construction as
  a linear structural equation model, in which each variable is a weighted sum
  of others and the matrix of weights is treated "as if it were a (weighted)
  graph" (Zheng et al., 2018, Section 2.1).
- **No such network was found** in two web searches on 2026-11-12, which were
  not systematic.
- **An engine's sensors do not act on one another.** In FD001 one hidden fault
  moves every sensor (NASA PCoE, 2008; Saxena et al., 2008, Section V), so
  equations can say which sensors belong together but not how much one passes
  to another. That fits the paper's graph, whose connections are only present
  or absent (Wen et al., 2026, Table 3) (this project's reading).

## Causes and timing

### Granger causality between sensors

**Came up** on 2026-11-16, from a self-published report on C-MAPSS that the
author brought, which ran Granger tests between FD001's sensors and named
"dominant sources" among them.

**Decision.** Not used.

**Why.**

- **The test asks something these files cannot show.** A Granger test asks
  whether one series' past improves the prediction of another's next value
  beyond what that series' own past gives (Granger, 1969). Each row of FD001 is
  one snapshot per flight from a simulator driven by hidden wear, with noise
  added to every output after the simulation (NASA PCoE, 2008; Saxena et al.,
  2008, Section V.B,
  [pp. 5–6](references/saxena_2008_damage_propagation_modeling.pdf#page=6)), so
  no sensor's reading on one flight acts on another's on the next (this
  project's reading).
- **Copies without any influence give the same answer.** Copies of the training
  engines built from a smooth trend per sensor plus fresh independent noise, in
  which no sensor can influence another, gave the same table as the real data:
  all 56 ordered pairs of the report's eight sensors significant, and 179 to
  182 of the 182 pairs of this project's fourteen, against 181 for the real
  data (a check of 2026-11-16, outside this repository).
- **A careful version finds nothing.** With the lags kept inside each engine and
  each engine's trend removed, no pair survives a correction for the number of
  tests when the trend is removed with a polynomial of degree 5, and the share
  that passes before the correction depends on the degree chosen (the same
  check).
- **No reviewed study does this.** A search of OpenAlex and Crossref on
  2026-11-16 found no reviewed paper that applies Granger causality to C-MAPSS.
- **Causal words belong to the network.** Shapley values, occlusion and node
  flipping change what the network is given and record what it predicts. They
  are experiments on the network, not on the engine, so "cause" can describe
  what the network uses, not why the engine fails (this project's reading).

### The moment degradation starts

**Came up** on 2026-11-14: from a chart of explanations over one engine's life,
can a cycle be found from which the sensors change all together, and does
C-MAPSS record when degradation starts?

**Decision.** Cannot be claimed from C-MAPSS. The thesis may say that the
explanations change regime at some cycle, never that degradation starts there.

**Why.**

- **The data record no onset.** NASA's description says only that each engine
  "develops a fault at some point" (NASA PCoE, 2008), and in the simulator the
  efficiency and flow fall ever faster from the first cycle (Saxena et al.,
  2008, Eq. 6, p. 5).
- **The 125-cycle ceiling on the labels is a modelling choice, not an
  onset.** It was read off the paper's Fig. 7 and lies in the range that
  earlier work found effective for such labels (assumption A-01); it says
  where the labels stop rising, not where wear begins (this project's
  reading).
- **The readings show no fixed onset.** For engine 5, the cycle at which the
  fourteen readings bend together slides from 186 to 149 as the last 50 cycles
  are cut off, as a smooth acceleration does and a fixed onset would not, and
  the single sensors' bends in the explanation values spread from cycle 69 to
  cycle 244 (a check of 2026-11-14, outside this repository).
- **The explanations' shared bend may be the label's.** The bend of the
  fourteen explanation values taken together stays between cycles 144 and 149
  when the record is cut, next to cycle 145, where engine 5's label leaves the
  ceiling (the same check). Training again with the ceiling at 100 and at 150
  cycles would show whether it moves with the label; that control was not run.

## Model designs

### DVGTformer or another architecture

**Came up** in the author's notes of 8 August 2026 ("Probably DVGTformer is the
best choice for FD004"), and on 2026-11-12, as the question whether a graph
transformer is consistently better.

**Decision.** ESTGNN, as published (Wen et al., 2026).

**Why.**

- **No architecture wins consistently.** In the one benchmark found that
  re-ran twelve graph methods under one setting, three designs lie within 0.12
  cycles of each other on FD001 (FC-STGNN 12.36, LOGO 12.39 and DVGTformer
  12.48), and the order changes with the subset (Y. Wang et al., 2025, Tables
  7, 8 and 14). The survey gives one value per method and subset, with no
  repeated runs.
- **Where the graph transformer leads, it leads by little.** DVGTformer (L.
  Wang et al., 2024) has the lowest error in five of the survey's seven
  columns, ahead by 0.25, 0.19 and 0.09 cycles on FD002 to FD004, with 850,557
  weights against FC-STGNN's 19,409, 44 times as many (Y. Wang et al., 2025,
  Tables 7, 8 and 14).
- **The thesis explains a published model.** Its question is how well
  explanation methods describe a published spatio-temporal graph network, so
  the network stays the published one (this project's reading).

### A graph step in every cycle, or one memory over the whole life

**Came up** on 2026-11-12: put a graph step at every cycle before the temporal
step, or let each sensor's LSTM keep its memory from the first cycle instead of
starting every 30-cycle window afresh.

**Decision.** ESTGNN's order kept: one LSTM per sensor over the window, then the
graph layers, with a fresh start for every window.

**Why.**

- **A graph step per cycle still needs a temporal step.** Most graph networks
  for remaining life do put the graph first and a temporal encoder after it
  (Y. Wang et al., 2025, Section 3.5.1), so the order would change but the
  temporal step would stay.
- **Many graph steps wash the sensors out.** On the paper's graph, thirty plain
  averaging steps shrink the differences between sensors to about 1 % of their
  size, against 17 % after three (a calculation of 2026-11-12, outside this
  repository, on random inputs without weights). Eight of the fourteen sensors
  also sit in three groups that the graph cannot tell apart (finding F-18);
  with the graph first, each group would be merged at every cycle before any
  trend is read.
- **One memory over the whole life means no windows.** Neighbouring windows
  share 29 of their 30 cycles, so carrying the memory from one into the next
  would feed the same cycles in again; a memory from the first cycle needs one
  step per cycle along the whole life. Test engines would then arrive with
  histories of different lengths, the shortest 31 cycles (finding F-03), and
  the network could count the engine's age, which no explanation by sensor
  covers (this project's reading).

### A TCN in place of each sensor's LSTM

**Came up** on 2026-11-14, when the author asked for a temporal convolutional
network (TCN), a stack of convolutions over time that only look backwards, as
another temporal stage to test in ablations.

**Decision.** Built and kept as an option; the LSTM stays the stage of the
explained network.

**Why.** On FD001, with a plan fixed before the runs, the two stages cannot be
told apart: the TCN's held-back error is 0.125 cycles higher than the LSTM's,
with p = 0.598, and their Shapley rankings agree as closely as two seeds of one
stage do, 0.750 between the stages against 0.715 and 0.772 between seeds
(assumption A-43). ESTGNN uses LSTMs (Wen et al., 2026), and the paper's own
TCN row describes another network, so no published figure may be set beside
this stage (assumption A-43).

### The usual fourteen sensors

**Came up** with the author's decision of 28 September 2026 to follow the
paper's set, which keeps `P15` and drops `NRc`, and again on 2026-11-29, when
the author asked to rerun the experiments with the fourteen sensors most other
studies use.

**Decision.** Kept as a second set, never the default (assumption A-44).

**Why.** The paper's set stays the default because this project re-implements
the paper and the paper uses it (finding F-26). On FD001 the usual set lowers
the test error only with the window summary, by 0.591 cycles on twenty new
seeds, and then through `P15`'s absence rather than anything `NRc` adds;
everywhere else no difference was resolved. It moves the explanations more than
the error: a ranking of sensors or connections from the default network changes
more between the two sets than between seeds (finding F-26).

### All 100 engines for 20 passes

**Came up** on 2026-11-14, when the author asked whether training with no
engines held back would need 100 or 200 passes over the data instead of about
20.

**Decision.** Recorded as finding F-24; the default training is unchanged.

**Why.** Of four training lengths, held-back engines choose 20 passes, and
training on all 100 engines for 20 passes scores 0.91 cycles lower than the
default; the author decided on 2026-11-14 to record this and keep the default
(finding F-24). The finding lists its limits: the same 100 test engines had
been looked at before the comparison was fixed, and 20 was the shortest length
tried (finding F-24).

### Gradient boosting, the most accurate model here

**Came up** with the comparison of ordinary models on 2026-10-03 (finding
F-22), and again on 2026-11-14, with the question why the paper's error is
lower than this code's.

**Decision.** Reported as a baseline, not as the network the thesis explains.

**Why.** Given each window's latest reading and slope, an untuned gradient
booster beats the default network clearly, and the network with the recurrent
stage on every seed, though by enough to pass the finding's statistical test
only when that network is trained the paper's way, and then only just, on a
row chosen after the first results were seen (finding F-22). The thesis
therefore makes no claim that ESTGNN is the most accurate model. It asks how
well explanation methods describe a published spatio-temporal graph network,
and a gradient booster has no graph whose use could be explained (this
project's reading).

## Tools

### Streamlit or React for this website

**Came up** on 2026-10-16, as the question why the code had no Streamlit or
React interface, and on 2026-11-14, as the question why this website is not
written in React.

**Decision.** Neither. The website runs on Python's own `http.server`, with
plain JavaScript and no build step.

**Why.** The standard-library server adds nothing that must be installed before
the documentation can be read, and converting the Markdown on the server avoids
shipping a large JavaScript library into the repository
([the website's judgement calls](../src/thesis_gnn_rul_xai/docsite/README.md#judgement-calls-made-in-this-folder)).
For React the advice of 2026-11-14 was not to move before the thesis is handed
in: it would add a Node toolchain and a rewrite of the front end that produces
no scientific result (this project's reading).

## References

Works marked "Cited only on this page" are not in
[the reading list](REFERENCES.md); the note under each says how much of it was
read. The others are given exactly as the reading list gives them, and its
entries say what each is used for and where its copy is.

**Arias Chao, M., Kulkarni, C., Goebel, K., & Fink, O. (2021).** Aircraft
engine run-to-failure dataset under real flight conditions for prognostics and
diagnostics. *Data*, *6*(1), 5. https://doi.org/10.3390/data6010005

> Cited on this page and, since 2026-12-05, in
> [the reading list](REFERENCES.md) and on [the N-CMAPSS page](resources/ncmapss.md).
> Sections 3.1 to 3.4 and Tables 2 and 5 were read on 2026-11-14 in a copy in
> the author's paper library, and the whole paper on 2026-12-05. The citation
> was checked against its Crossref record on 2026-12-01.

**Arias Chao, M., Kulkarni, C., Goebel, K., & Fink, O. (2022).** Fusing
physics-based and deep learning models for prognostics. *Reliability
Engineering & System Safety*, *217*, 107961.
https://doi.org/10.1016/j.ress.2021.107961

> Cited only on this page. Read in full on 2026-12-01 in its preprint,
> arXiv:2003.00732v2 (https://arxiv.org/abs/2003.00732v2), a copy the author
> supplied; the sections and tables cited are the preprint's. The citation was
> checked against its Crossref record on 2026-12-01.

**Brunton, S. L., Proctor, J. L., & Kutz, J. N. (2016).** Discovering governing
equations from data by sparse identification of nonlinear dynamical systems.
*Proceedings of the National Academy of Sciences*, *113*(15), 3932–3937.
https://doi.org/10.1073/pnas.1517384113

> Cited only on this page, as the source of SINDy that the repository of
> SaulVanCode (n.d.) names. Not read; the citation was checked against its
> Crossref record on 2026-12-01.

**Devie, A., Baure, G., & Dubarry, M. (2018).** Intrinsic variability in the
degradation of a batch of commercial 18650 lithium-ion cells. *Energies*,
*11*(5), 1031. https://doi.org/10.3390/en11051031

> Cited only on this page. Read on 2026-11-12 for the experiment behind the
> file of Viñuales (2022). The citation was checked against its Crossref record
> on 2026-12-01.

**Forest, F., Rombach, K., & Fink, O. (2025).** Interpretable prognostics with
concept bottleneck models. *Information Fusion*, *124*, 103427.
https://arxiv.org/abs/2405.17575

> Cited only on this page. Section 4.2 was read on 2026-11-14 in a copy in the
> author's paper library. The journal's details were not checked against a
> publisher's record.

**Granger, C. W. J. (1969).** Investigating causal relations by econometric
models and cross-spectral methods. *Econometrica*, *37*(3), 424–438.
https://doi.org/10.2307/1912791

> Cited only on this page, for the definition of the test. Not read; the
> citation was checked against its Crossref record on 2026-12-01, which gives
> the first page only.

**Holdijk, L., Boon, M., Henckens, S., & de Jong, L. (2021).** [Re]
Parameterized explainer for graph neural network. *ReScience C*, *7*(2), #7.
https://doi.org/10.5281/zenodo.4834242

**Ihab, R. (2026).** *Battery Remaining Useful Life (RUL) Dataset* (Version 1)
[Data set]. Kaggle.
https://www.kaggle.com/datasets/razanihababdellatif/battery-remaining-useful-life-rul-dataset

> Cited only on this page. The page and its files were read on 2026-11-12.

**Jiang, F., Hou, X., & Xia, M. (2024).** Spatio-temporal attention-based hidden
physics-informed neural network for remaining useful life prediction
(arXiv:2405.12377). arXiv. https://arxiv.org/abs/2405.12377

> Cited only on this page. Its abstract and its FD001 results were read on
> 2026-12-01.

**Kerr, N. L. (1998).** HARKing: Hypothesizing after the results are known.
*Personality and Social Psychology Review*, *2*(3), 196–217.
https://doi.org/10.1207/s15327957pspr0203_4

> Cited only on this page. Its abstract and its Crossref record were read on
> 2026-12-01.

**Li, P., Liu, X., & Yang, Y. (2021).** Remaining useful life prognostics of
bearings based on a novel spatial graph-temporal convolution network.
*Sensors*, *21*(12), 4217. https://doi.org/10.3390/s21124217

> Cited only on this page. Its construction of the graph was read on
> 2026-12-01. The citation was checked against its Crossref record the same
> day.

**Lundberg, S. M., & Lee, S.-I. (2017).** A unified approach to interpreting
model predictions. In I. Guyon, U. von Luxburg, S. Bengio, H. Wallach,
R. Fergus, S. Vishwanathan, & R. Garnett (Eds.), *Advances in Neural
Information Processing Systems 30 (NIPS 2017)* (pp. 4765–4774).
https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html

**Luo, D., Cheng, W., Xu, D., Yu, W., Zong, B., Chen, H., & Zhang, X. (2020).**
Parameterized explainer for graph neural network. In *Advances in Neural
Information Processing Systems 33 (NeurIPS 2020)* (pp. 19620–19631).
https://arxiv.org/abs/2011.04573v1

**NASA Prognostics Center of Excellence. (2008).** readme.txt, the description
of the C-MAPSS data set distributed inside its zip file. NASA Prognostics Data
Repository.

**SaulVanCode. (n.d.).** *protoscience-nasa-experiments* [Computer software].
GitHub. https://github.com/SaulVanCode/protoscience-nasa-experiments

> Cited only on this page. Its README, row E061, was read on 2026-12-01.

**Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008).** Damage propagation
modeling for aircraft engine run-to-failure simulation. In *2008 International
Conference on Prognostics and Health Management* (pp. 1–9). IEEE.
https://doi.org/10.1109/PHM.2008.4711414

**Schnake, T., Eberle, O., Lederer, J., Nakajima, S., Schütt, K. T., Müller,
K.-R., & Montavon, G. (2022).** Higher-order explanations of graph neural
networks via relevant walks. *IEEE Transactions on Pattern Analysis and
Machine Intelligence*, *44*(11), 7581–7596.
https://doi.org/10.1109/TPAMI.2021.3115452

**Sundararajan, M., Taly, A., & Yan, Q. (2017).** Axiomatic attribution for deep
networks. In *Proceedings of the 34th International Conference on Machine
Learning* (Vol. 70, pp. 3319–3328). PMLR.
https://proceedings.mlr.press/v70/sundararajan17a.html

> Cited only on this page, because the Exposé names it as the source of
> Integrated Gradients. Not read.

**Tefera, Y., Van Baelen, Q., Meire, M., Luca, S., & Karsmakers, P. (2025).**
Constraint-guided learning of data-driven health indicator models: An
application on the Pronostia bearing dataset (arXiv:2503.09113). arXiv.
https://arxiv.org/abs/2503.09113

> Cited only on this page. Section 3.2 of version 1 was read on 2026-12-01.

**Viñuales, I. (2022).** *Battery remaining useful life (RUL)* (Version 3) [Data
set]. Kaggle.
https://www.kaggle.com/datasets/ignaciovinuales/battery-remaining-useful-life-rul

> Cited only on this page. The page, the file and the code that made it
> (https://github.com/ignavinuales/Battery_RUL_Prediction) were read on
> 2026-11-12.

**Wang, B., Lei, Y., Li, N., & Li, N. (2020).** A hybrid prognostics approach for
estimating remaining useful life of rolling element bearings. *IEEE
Transactions on Reliability*, *69*(1), 401–412.
https://doi.org/10.1109/TR.2018.2882682

> Cited only on this page. Not read: the description of the XJTU-SY data comes
> from the data's repository
> (https://github.com/WangBiaoXJTU/xjtu-sy-bearing-datasets), read on
> 2026-12-01, which asks users to cite this paper. The citation was checked
> against its Crossref record the same day.

**Wang, F., Zhai, Z., Zhao, Z., Di, Y., & Chen, X. (2024).** Physics-informed
neural network for lithium-ion battery degradation stable modeling and
prognosis. *Nature Communications*, *15*, 4332.
https://doi.org/10.1038/s41467-024-48779-z

> Cited only on this page. Its method (Eqs. 6 to 9) and Tables 1 and 2 were
> read on 2026-12-01.

**Wang, L., Cao, H., Ye, Z., Xu, H., & Yan, J. (2024).** DVGTformer: A
dual-view graph Transformer to fuse multi-sensor signals for remaining useful
life prediction. *Mechanical Systems and Signal Processing*, *207*, Article
110935. https://doi.org/10.1016/j.ymssp.2023.110935

**Wang, Y., Wu, M., Li, X., Xie, L., & Chen, Z. (2025).** A survey on graph
neural networks for remaining useful life prediction: Methodologies,
evaluation and future trends. *Mechanical Systems and Signal Processing*,
*229*, Article 112449. https://doi.org/10.1016/j.ymssp.2025.112449

**Wen, J.-R., Liang, C.-J., Choy, Y.-S., Fei, C.-W., Li, J., & Keshtegar, B.
(2026).** Explainable spatiotemporal graph neutral network with dynamic SHAP
enhancement for aeroengine RUL prediction. *Aerospace Science and Technology*,
*168*, 110875. https://doi.org/10.1016/j.ast.2025.110875

**Ying, R., Bourgeois, D., You, J., Zitnik, M., & Leskovec, J. (2019).**
GNNExplainer: Generating explanations for graph neural networks. In
*Advances in Neural Information Processing Systems 32 (NeurIPS 2019)*.
https://arxiv.org/abs/1903.03894v4

**Yuan, H., Yu, H., Gui, S., & Ji, S. (2023).** Explainability in graph neural
networks: A taxonomic survey. *IEEE Transactions on Pattern Analysis and
Machine Intelligence*, *45*(5), 5782–5799.
https://doi.org/10.1109/TPAMI.2022.3204236

**Zheng, X., Aragam, B., Ravikumar, P., & Xing, E. P. (2018).** DAGs with NO
TEARS: Continuous optimization for structure learning. In *Advances in Neural
Information Processing Systems 31 (NeurIPS 2018)*.
https://arxiv.org/abs/1803.01422

> Cited only on this page. Sections 1, 2 and 5 of the arXiv version were read
> on 2026-11-12.
