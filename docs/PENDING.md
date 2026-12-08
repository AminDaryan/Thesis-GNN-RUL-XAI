# Pending work

Things known to be wrong, unmeasured or unfinished, written down so they are not
rediscovered from scratch. Every entry says **what** is wrong, **how to check**
it, and **what finishing it looks like**, so a session with the budget for it can
pick one up without re-deriving the context.

Add to this file whenever you find something you are not fixing now. Delete an
entry when it is done — a stale entry here is worse than no entry, because the
next reader will spend budget confirming it is already fixed.

Ordered by consequence, not by effort. Identifiers are never reused, so a
gap in the numbering means an entry was finished and removed.

---

## P-12 — The data-driven graph on FD002 and FD004

Assumption A-27 sets the paper's Table 3 beside a graph of the 41 most strongly
correlated sensor pairs. On FD001 it is now measured with and without the
recurrent stage, at one commit each, and on held-back summaries no pass was
chosen by (both added to A-27 on 2026-10-02): the two graphs cannot be told
apart on the test engines either way. What is left:

**FD002 and FD004 are untouched by A-27.** There the correlations are measured
after per-condition scaling. The sensitivity study (entry P-26) trains the
correlation graph beside its reference on FD002, FD003 and FD004 with the
recurrent stage; its FD002 and FD004 cells are finished.

**What finishing looks like:** once the study is complete and its code state
checked (entry P-26), the correlation-graph cells set beside the reference
cells, paired by seed, with held-back error beside test error, added to A-27,
and this entry deleted.

---

## P-10 — The audit of 2026-09-08: the control graphs are built but not trained

`docs/audits/AUDIT_2026-09-08_response.md` answers all eleven of the audit's items. On
2026-10-03 the last code items were done: the run record's split field
(item D-4), ASUE's undefined case (item D-11, assumption A-39), the
regularisation entry (assumption A-40), and the control graphs of item D-2 —
random graphs with 41 edges and degree-preserving rewirings of Table 3, built
as `--graph random` and `--graph rewired` (assumption A-41). What is left is
their training:

- from a clean checkout of the commit that adds them, all six on one device,
  five seeds each, as assumption A-41 lists: the default and the two controls,
  with the last-cycle stage and with the recurrent stage;
- then A-41's "How much it matters", its summary row, the dated note in A-19,
  `README.md`, `graph/README.md` and the response's D-2 paragraphs filled from
  them, and `tests/test_graph_controls.py`'s stored-run test run once.

**What finishing looks like:** those runs stored and written up, and this entry
deleted.

---

## P-13 — The matrix explorer, deferred

The component notebooks are built: `notebooks/temporal/` and `notebooks/graph/`
(2026-10-02 and 2026-10-03), each reading stored five-seed runs, and notebook
02's graph comparison moved into the graph folder. On 2026-10-02 the author
decided to build the notebooks and not, for now, the documentation site's
matrix explorer: a grid of temporal stage x sensor graph x graph rescaling in
which every cell shows the stored five-seed result with its commit, and every
unmeasured cell is visibly empty and shows the command that would fill it. The
playground must not train for it (argued on 2026-09-09: a number shown in a
browser and never written to `reports/` with its commit cannot be quoted or
reproduced).

**What finishing looks like:** a decision by the author to build it, then the
grid in the playground reading `training/stored.py`.

---

## P-14 — Codes used as words outside the documents the check covers

`scripts/check_prose.py` now fails when a code such as `A-07` is used as a word
instead of as a pointer, in the READMEs, `docs/learn/` and the notebooks. It does
not look at:

- **The log itself**, `docs/assumptions/` and `docs/findings/`, where entries
  refer to one another by code hundreds of times ("under A-22's rule", "see
  F-10"). It is the log, so a code there has its entry one click away, but the
  author's instruction covers it.
- **`docs/LITERATURE_BASIS.md`** and the dated audits and reviews. The dated
  documents are records of what was written then and should not be rewritten.
- **`scripts/train.py --help`**, whose option texts end in "(A-19)" and the like.

The playground's cautions were on this list until 2026-09-17; they now say the
thing in words and put the code after it in parentheses, as a link to the entry.

**What finishing looks like:** the log's cross-references rewritten with the
thing said in words; the check extended to `docs/assumptions/` and `docs/findings/` with entry
headings and table identifier columns exempt.

---

## P-26 — Complete the fixed-setting sensitivity study on FD002, FD003 and FD004

The 18-scenario, five-seed study completed on FD001 on 2026-09-29 has not yet
been run on the other three C-MAPSS sub-datasets.  The author requested the
same scenarios while keeping the graph layer widths, first fully connected
width, windows per update, passes over the training data, first seed,
recurrent hidden size, numbers handed to the graph per sensor, label ceiling,
window length, cycles between windows and smoothing weight on the newest
reading unchanged.

**The running study is mixing code states (found 2026-10-01).** The study
started on 2026-09-30 in `reports/sensitivity_fd65a3b-dirty_20260930T160040Z/`
was still running then. It trains each scenario in a fresh `scripts/train.py`
process, and since the package is installed in editable mode, each process
uses the code in the working tree as it stands when that process starts, not
the code the study started with. Its first 34 runs record `fd65a3b-dirty`.
`runs/FD003/scaling_minmax_global`, finished at 22:59 on 2026-10-01, records
`692d2d4-dirty`: a commit made that evening, plus whatever several sessions had
uncommitted at that moment. Counted again at 16:57 on 2026-10-02, 46 of its 54
runs had finished, and 12 of them record a later state than the folder's name:
`692d2d4-dirty` 3, `148f260-dirty` 1, `ce7e305-dirty` 6, `bbc6618` 2. Counted
on 2026-11-15, all 54 have finished and 20 record a later state: `19dceb5` 7,
`ce7e305-dirty` 6, `692d2d4-dirty` 3, `bbc6618` 2, `bbc6618-dirty` 1 and
`148f260-dirty` 1. Each run's own `code_state` keeps that run
reproducible, but the folder name no longer describes everything inside it, and
`test_the_directory_name_of_every_run_carries_its_commit` failed because of it,
which kept the checks on GitHub red once the runs were stored there. Since
2026-11-15 that test lets this one folder through, and fails if the folder stops
needing it; this weakens the check until the runs are redone. Either restart
the remaining scenarios from a committed tree in a folder of their own, or
compare runs only within one recorded commit.

**What finishing looks like:** run all 18 predefined scenarios with five seeds
on FD002, FD003 and FD004; retain each run's code identity and measured files;
make grouped runs visible in the website's Run History; report the mean and
seed-to-seed spread of every measure; record the resulting cross-dataset
finding in `docs/findings/`; remove the exemption for this folder from
`test_the_directory_name_of_every_run_carries_its_commit` in
`tests/test_docsite.py`; run the relevant tests; and delete this entry.

---

## P-27 — Citations still to check, found while collecting the cited papers

On 2026-10-01 and 2026-10-02 every cited paper was located, copied into
`docs/references/` and checked against the places this repository cites it
(`docs/REFERENCES.md` says which version each copy is). The readings that check
turned up in `docs/LITERATURE_BASIS.md`, finding F-12, assumptions A-13, A-17
and A-19, the folder READMEs, notebook 01 and the Resources pages were
confirmed in the copies and corrected on 2026-10-02, each with a dated note;
the recurrent cells' starting values became assumption A-34. What is left:

**Works cited but not held.** Heimes (2008) and Li, Ding and Sun (2018) are
IEEE and Elsevier papers; Shi et al. (2024) is Elsevier; Shapley (1953) is a
book chapter; Young (1985), to whom Lundberg and Lee credit the uniqueness of
the Shapley value, is a journal article; Kapoor and Narayanan's 2023 article is
held only as its 2022 preprint (cell.com refuses scripted downloads); Holdijk
et al. (2021) is free on Zenodo, which refused this network. Until they are
obtained, the claims attributed to Heimes (the 120–130 ceiling, assumption
A-01), Holdijk et al. (PGExplainer's sensitivity, assumption A-29), and Shapley
and Young (the uniqueness conditions) are unchecked against their sources.
Spearman (1904), cited since 2026-11-14 on the C-MAPSS page for the name
"attenuation" (finding F-23), is free from the Internet Archive, which refused
this network; its two passages were checked against the Internet Archive's
text of the scan, made by character recognition, not against the scan itself.
Bai, Kolter and Koltun (2018), the design of the TCN stage (assumption A-43),
is free from arXiv, and its quotations were checked against version 2's text
on 2026-11-15, but no copy has been downloaded, so nothing ties those section
numbers to a checksum. Liu et al. (2023), Wen et al.'s reference 53, is open
access; only its abstract and its description of the model have been read.

- Wen et al.'s Table 7 gives the row "TCN [53]" a score of 4065 on FD001,
  where the abstract of the article it cites, Liu et al. (2023), gives 161;
  their Table 8's RMSE for the row, 18.01, is the abstract's. Read the
  article's results table (its Table 4, an image on the publisher's page) and,
  if it says 161 too, write the disagreement up as a finding about the paper.

- `README.md`'s glossary entry on data leakage credits Kapoor and Narayanan
  with more than the preprint's sentence says; check it against the 2023
  article once held.

**What finishing looks like:** the missing works obtained and added to
`manifest.json` and `docs/REFERENCES.md` (or the claims resting on them marked
as unchecked), the Kapoor sentence checked, and this entry deleted. (The IMTSO-GCN leads this
entry also held were confirmed in the copy and written into finding F-12 and
`docs/LITERATURE_BASIS.md` on 2026-10-02 and 2026-10-03.)

---

## P-30 — Sentences on the documentation pages that no held source supports

On 2026-10-18 the author asked for every statement on the documentation pages
to carry a source, cited the way papers cite theirs. All 17 pages under Learn
and Resources now do, checked against the held copies; the record is
`docs/audits/AUDIT_2026-10-19_docs_sources.md`. That check left 58 sentences
that teach something the page needs but that no held copy states. The audit
lists every one, in four groups, with what is missing:

- **Plain-word explanations of standard terms** (39): a spool, the Rankine
  scale, a paired *t*-test, a softmax and the like. Textbook definitions that
  no held copy gives.
  The section "What the FD001 training engines look like", added to the
  C-MAPSS page on 2026-11-14, adds four more: a median, a percentile, a
  standard deviation, and that the variance of a sum or a difference of two
  unrelated draws is the sum of their variances. Its own reasoning is marked
  as the page's.
- **Why information must not leak from the test engines** (6): the reading
  list's source, Kapoor and Narayanan (2023), is held only as its 2022
  preprint (see the entry above).
- **Sources needed but not held** (2): the GNN-LRP authors' code, which sets
  the explanation rule's gamma per layer, and any paper on peephole
  connections.
- **The project's own reasoning, not marked as such** (11). Two of them
  describe the Mean and Full window options for the step before the graph
  layers, which this project added and the worked examples page describes,
  but which no assumption entry records, unlike the GRU stage (assumption
  A-36).

**How to check:** read the audit's four tables; `tests/test_citations.py`
cannot see any of this, because it compares citations only with the lists.

**What finishing looks like:** the author decides, group by group, whether a
sentence stays as the page's own explanation (marked as such where it is
reasoning), gets a source added to `docs/REFERENCES.md` and its copy to
`docs/references/`, or is reworded; the Mean and Full window options get an
assumption entry each, or one between them; the pages are changed and
`pytest tests/test_citations.py tests/test_links.py` and
`python scripts/check_prose.py` pass; and this entry is deleted.

## P-31 — The default's five-seed figure moves with the PyTorch version, and the Reading results page does not say which it quotes

`docs/learn/06_reading_results.md`, under "One seed is not a result", gives
16.496 ± 0.415 as what "the current default settings" produce, from
`fd001_physics_row_cap_5seed_varsplit_cfgba82e3_5602773-dirty_20260914T233911Z`,
trained under PyTorch 2.13.0 on the processor. The settings are still the
default's: `ba82e3` and `818b40` are the same settings under the digest rule
before and after 2026-10-03, which stopped counting the prose notes (finding
F-09). But on 2026-10-19 the same settings at `a05da94`, under PyTorch 2.14.1
on the processor, gave 16.689 ± 0.246 over the same seeds
(`reports/fd001_physics_row_cap_5seed_varsplit_cfg818b40_a05da94_20261019T091343Z`,
trained to measure smoothing for assumption A-04), close to the 16.690 ± 0.229
that assumption A-07 records under PyTorch 2.5.1 on a graphics card. A-07
says no stored run separates the device from the PyTorch version; this one is
on the processor, so the device alone does not explain the 16.496, but it also
differs from the 2.13.0 runs in commit, so the code is not ruled out either.

The number of processor threads is a fourth candidate. It alone moves a
trained network: on 2026-11-14 one seed of the recurrent stage gave a test RMSE
of 13.040 with two threads, 13.508 with one and 12.416 with four, from the same
code on the same machine (`src/thesis_gnn_rul_xai/utils/README.md`). Every
run's `summary.json` records `environment.torch_threads`: the 2.13.0 runs at
`5602773-dirty` and `f4f40ad` recorded 8, and the `a05da94` run's count, which
is not in the cloud copy of `reports/`, has not been read.

**How to check:** train the default at `f4f40ad`, whose clean checkout
reproduced 16.496 under 2.13.0, again under PyTorch 2.14.1 on the processor,
with the thread count the 2.13.0 run recorded, and compare seed by seed.

**What finishing looks like:** A-07's paragraph on the two figures says which
of code, version or device moves them, and the Reading results page names the
PyTorch version (and device) its figure was trained under.

## P-32 — The network without graph layers is built, not measured, and its clean control is not built

Since 2026-11-13 `scripts/train.py --spatial none` removes the three graph
layers and puts nothing in their place (assumption A-42), so the paper's
"ESTGNN w/o GCN" row (16.42 on FD001, Table 11) can be set beside a run. Only
smoke runs of one seed and three passes exist, which are not results.

**What is left.**

- **The five-seed runs**, from a clean checkout of the commit that adds the
  option, each beside the same configuration with its graph layers at the same
  commit, paired by seed: `--spatial none --temporal lstm` against
  `--temporal lstm`, and `--spatial none` against the default. Test RMSE is the
  measure; both comparisons read together at 0.05 / 2 (assumption A-37). The
  recurrent pair needs saying which weights were kept (finding F-16). Then A-42's
  "How much it matters", its summary row and `README.md` section 12 filled from
  them.
- **The control that keeps every learned number.** Removing the graph layers
  removes 59,680 of the default's 61,729 learned numbers, so it cannot separate
  the connections from the size. A graph in which each sensor is joined only to
  itself, run through the same three graph layers, keeps all 61,729 and removes
  only the passing between sensors. The audit of 2026-09-08 measured one over
  three seeds outside any stored run (item D-2); here it would be a new
  `--graph` value with its own assumption entry, then the same paired runs.

**What finishing looks like:** the runs stored and written up in A-42, the
control built, trained and written up (or the author deciding against it), and
this entry deleted.

---

## P-44 — DS01's comparison with ordinary models drew windows, not engines

Added 2026-12-07. `scripts/baselines.py` resampled the test set column by
column. On C-MAPSS a column is an engine; on N-CMAPSS every window of a test
engine is scored (assumption A-49), so it drew DS01's 225 test windows as if
they were 225 engines, and its 95 % intervals are far too narrow. It now draws
engines, each with all its windows, and its labels count 18 inputs, not 14,
on N-CMAPSS (`evaluation/README.md`). The table stored on 2026-12-06,
`reports/baselines_ds01_ncmapss_complete_row_cap_5seed_varsplit_nogcn_cfg9c8e6e_9230eed-dirty_20261206T014037Z`,
has the old intervals and labels; its RMSEs, differences and t-tests do not
depend on either.

**What finishing looks like:** `python scripts/baselines.py --run
ds01_ncmapss_complete_row_cap_5seed_varsplit_nogcn_cfg9c8e6e_9230eed_20261206T013851Z`
re-run with this code, the old folder deleted, this entry deleted. With four
test engines there are only 256 possible draws, so expect wide intervals.

---

## P-41 — N-CMAPSS: every file is read but one; only DS01 is trained

Added 2026-12-05; updated 2026-12-07. The reader, the pipeline and the
playground take N-CMAPSS (assumptions A-47, A-48 and A-49). DS01 has been read
on the author's computer and trained in several five-seed configurations
(`reports/ds01_ncmapss_*`). DS02 to DS07, DS08a and DS08c were read on
2026-12-07, in the Claude desktop app's Linux machine, with the project's own
reader; its DS01 table matched the one read on Windows value for value. Their
tables are in `data/processed/ncmapss/`, so the playground loads them without
h5py. DS08d's file is cut short (32 bytes fewer than its header says) and
cannot be opened; DS08b and DS08e are not on the author's computer. These are
open:


- **The real files' layout.** Whether every real file has the variable names
  of Tables 4, 5, 7 and 8, and the engine counts of Table 2. The reader stops
  on a wrong name and warns on a wrong count.
- **How long the first read takes, and the memory it uses,** on a file of 6 to
  10 million rows.
- **What averaging a flight costs** (A-48). The spread of the label inside a
  flight and the number of flights whose health state changes inside them are
  recorded on the first read; they have not been looked at.
- **The error of the network on N-CMAPSS,** over five seeds, beside the
  simplest baselines on the same engines. No published ESTGNN figure exists
  for N-CMAPSS, so there is nothing to reproduce; the baselines are the
  comparison.
- **The change-of-module test** (DS01, DS04, DS05, DS07) the author has in
  mind, with the expected sensors written down before training (A-47, "What
  it does not settle"). The answer key now exists (assumption A-52, `scripts/ground_truth.py`):
  how far the wear moves each sensor, flight conditions held fixed. On DS01
  it ranks T48, T50 and Nc first; on DS04 T48, T50, Nc and T30; on DS05 Nc,
  T48, T50 and T30; on DS07 T50, T48, Nc and T30. The same few sensors lead
  in all four, so a test that only asks which sensors an explanation puts
  first can hardly tell the modules apart; the signs and the sizes of the
  responses differ more. One seed of one run has been set beside it
  (2026-12-07, the correlation graph with the LSTM stage, seed 46, validation
  engine 5): its Shapley values and its walks both put the same three sensors
  first, and below them follow neither the key nor each other. Open: every
  seed, every sub-dataset that wears one module, and both explanations, with
  `scripts/ground_truth.py --run`. DS04, DS05 and DS07 need their first read.
- **The correlation graph on N-CMAPSS follows the flight, not the wear.** In
  DS01's correlation graph (seed 46, the same in the last-flight and the LSTM
  runs) the 41 strongest pairs join the pressures, altitude and inlet
  temperature, which all follow the flight; T48, T50, Nf, Mach and TRA have no
  connection and Nc only one, to T30. A correlation graph built after the
  flight conditions are taken out of the readings would follow the wear
  instead; not built.
- **The physical graph of Zhou et al. (2027) on N-CMAPSS** (A-50, added
  2026-12-06). Whether it changes the error, or the explanations, against the
  every-node and the correlation graphs. If the explanations follow the worn
  module only with it, the match may come from the graph.
- **What a flight condition's explanation means.** Its Shapley value compares
  this flight with an average one (`explain/README.md`, "On N-CMAPSS"). How the
  four flight-condition values are reported beside the 14 sensors' has to be
  fixed before the change-of-module test.
- **Choices the published graph networks make differently**
  (`docs/resources/ncmapss.md`, "What other graph networks do with
  N-CMAPSS"): windows of samples within a flight instead of one row per
  flight (A-48), virtual sensors among the inputs (refused by A-47), and the
  flight conditions taken out of the readings by a model of the healthy
  engine instead of given as nodes. None is built here; each would need its
  own entry before it is.
- **Labelled connections on N-CMAPSS** (A-51, added 2026-12-06).
  `--graph zhou --spatial rgcn` runs on N-CMAPSS with Zhou et al.'s five
  processes as labels; the five-seed comparison against `--graph zhou` with
  the paper's layers is open, as for C-MAPSS under P-40. The full text of
  Tian et al. (2026), whose graph has flight-condition and sensor nodes, has
  not been read (paywalled); if the author's library gives it, A-51's
  section on it should be checked against it and the labels compared.
- **The OpenAlex hits not read** (2026-12-06): about a dozen further graph
  networks on N-CMAPSS were found and not read, among them Jiang et al.
  (2026), Liu et al. (2026) and Qu et al. (2026). The comparison table of
  `docs/resources/ncmapss.md` covers six studies only.

**How to check:** download the zip (`data/raw/README.md`) and put the `.h5`
files anywhere under `data/raw/`; the author's are in
`data/raw/N-MAPSS Dataset/`. Install `h5py` into the Python that runs the
jobs: the error names it. Run
`python scripts/prepare_data.py --check --subset DS01`, then
`python scripts/train.py --subset DS01` and read `summary.json` and the log;
`--graph zhou` gives the physical graph.

**What finishing looks like:** each point measured and written into A-47, A-48
or A-49, the real-file test of `tests/test_ncmapss.py` run once with the
file present, and this entry deleted.

---

## P-40 — The graph layers with labelled connections are built, not measured, and their control is not built

Since 2026-12-05 `scripts/train.py --spatial rgcn` labels each of the paper's
41 connections with the step of its construction that joins the pair and gives
each label, and each sensor's tie to itself, its own table of multipliers
(assumption A-46). No stored run of it exists; it has only been tried in a
smoke run of one seed and a few passes, which is not a result.

**What is left.**

- **The five-seed runs**, from a clean checkout of the commit that adds the
  option, each beside the same configuration with the paper's graph layers at
  the same commit, paired by seed: `--spatial rgcn` against the default, and
  `--spatial rgcn --temporal lstm` against `--temporal lstm`. Test RMSE is the
  measure; both comparisons read together at 0.05 / 2 (assumption A-37). The
  recurrent pair needs saying which weights were kept (finding F-16). Then
  A-46's "How much it matters" and its summary row filled from them.
- **The control that keeps the size and takes the meaning away.** The labelled
  layers learn 82,369 numbers against the default's 61,729, so a difference in
  error cannot be credited to the labels alone. The same layers with the 41
  labels shuffled among the connections, each step keeping its number of
  connections, would keep the size and remove the meaning; it would be a new
  setting with its own assumption entry, then the same paired runs.

**What finishing looks like:** the runs stored and written up in A-46, the
control built, trained and written up (or the author deciding against it), and
this entry deleted.

---

## P-34 — Figures keep the text's line, not the 1080 pixels the site's README describes

The website's README says, under "How every page fits the screen", that on a
wide screen "tables, code and figures may grow beside it to 1080" and that "At
1920 a figure is 1080 pixels wide beside 848 of text"; the comment above
`.prose` in `assets/app.css` says the same. The rule under that comment,
`.prose > .figure { width: 100%; max-width: min(var(--text-w), 100%); }`, holds
every figure to the text's line instead, and `.prose .figure-svg { min-width:
820px; }` never lets a drawing shrink below 820 pixels. A figure therefore fits
only where the serif font's 74 characters come to 846 pixels or more (820 for
the drawing and 26 for the box's padding and border), as the README's 848 for
Sitka Text on Windows does. Where they come to less, every figure on the
documentation pages scrolls sideways at every screen width. Measured on
2026-11-15 in Chromium on Linux, where the page's font list falls through to
Caladea: inside its border a figure's box is 687 pixels wide at 1024, 1280,
1366, 1440, 1536 and 1920 pixels, while its drawing and padding take 844, so
157 pixels of each figure are out of sight until it is scrolled, although the
article's column beside it is 864 to 1080 pixels wide at those widths. Which
font a Mac takes from the list, whose first entry is Charter, and how wide its
74 characters are, has not been measured.

**How to check:** on any page with a figure, `docs/resources/cmapss.md` for
one, compare each `figure.figure` element's `clientWidth` with its
`scrollWidth`.

**What finishing looks like:** the author decides which of the two is meant.
Either figures go back to `min(var(--measure-wide), 100%)`, which in the
measurement above fits every figure at every one of those widths, or the
README and the comment are corrected to say figures keep the text's line. Then
the README's 16 widths are measured again, with pictures before and after, and
this entry is deleted.

---

## P-35 — On the graph layout under Explain predictions, lines run through numbers and behind markers

Under Explain predictions the picture of the engine has a second arrangement,
"Graph layout". It leaves the engine out and puts the 14 markers where the
sensor graph's own layout places them (`_graph_layout()` in
`docsite/figures.py`, handed to the page as `graph.positions`), with every
marker's number printed below it. Measured on 2026-11-15 for the paper's
graph and its 41 connections, with the test the engine's markers are held to:
each connection is a straight line between its two markers' centres, a
marker's outline is widened by 3 units, and a number is taken as a box 56
units wide and 15 high that starts 31 units below its marker's centre.

- 2 connections run behind a marker they do not end on: T30 to Ps30 behind
  P30, and Nc to htBleed behind W31.
- 20 connections run through the number of a marker they end on, which leaves
  10 of the 14 numbers with at least one line through them. Every number has
  an outline in the background's colour, so no digit is cut: the line is
  broken where it passes the number instead. With one sensor selected the
  other markers' numbers fade, outline included, and the selected sensor's
  lines show through them: with T30 selected, its lines to P30, Ps30, phi and
  htBleed do.

On the engine cutaway both counts have been 0 since the redraw of that day
(assumption A-31), and `tests/test_examples.py` holds both. The redraw
was asked for the engine and left this layout's rules alone, but it made the
drawing's box taller, 688 units where it was 620, and this layout is stretched
to the box, so the counts moved here too: before it they were 4 and 17.

Moving the numbers alone does not clear them. Counted as crossings of one
line with one number, there are 21 now. Giving each number whichever of below
and above fewer lines cross leaves 6, and allowing a place to the left or the
right of the marker as well leaves 2 (tried on the same positions on
2026-11-15).

**How to check:** read `graph.positions`, `graph.width` and `graph.height`
from `/api/playground/options`, place each marker at
`[75 + x / width * 1000, 35 + y / height * 613]` as `at()` in
`assets/engine-view.js` does, and test every connection's line against every
other marker's outline and against every number's box. Or open a stored run's
explanation, switch to Graph layout, and look at the numbers under phi,
htBleed and Ps30.

**What finishing looks like:** markers and numbers placed on this layout so
that no connection runs behind a marker it does not end on and none runs
through a number, a test that holds both as the engine's does, pictures
before and after, the sentence about the graph layout in the playground's
README brought up to date, and this entry deleted.

---

## P-36 — The last-reading network's Shapley values read four sensors against their direction with wear

Found on 2026-11-15 by the comparison of temporal stages (assumption A-43,
which has the numbers and the code). In the network that hands the graph each
sensor's last reading, the default, every Shapley value had the sign opposite
to that reading's distance from the average training window, on all of them
with the readings mapped onto 0 to 1 and on 0.989 ± 0.017 with the default
rescaling, in runs trained for that comparison. So a low P30, phi, W31 or W32,
readings that fall as an engine wears, adds life in those explanations, while
a network with a learned stage before the graph reads each of the fourteen in
its own direction. For P30 and W31 the graph forces it: each shares its column
of the rescaled graph with a sensor that rises with wear, Ps30 and Nc (finding
F-18), so the prediction depends on each pair only through the sum of its two
readings. For phi and W32 nothing found so far forces it.

**What is left.**

- **The stored run the documentation explains.** Count the same share, sensor
  by sensor, for the five-seed run of `config/fd001.yaml` that
  `notebooks/xai/` and the website load, to see whether its explanations do
  the same.
- **Every place that reads a physical meaning into those signs**, on the
  website, in the notebooks and in the READMEs: correct it, or say that it
  describes the network and, for these four sensors, runs against the data.
- **Why phi and W32.** The prediction depends on the fourteen readings only
  through eight combinations of them, because the rescaled graph has only
  eight independent rows (finding F-18). Whether those eight allow phi and W32
  the other sign at all, or whether training merely did not find it, is not
  known.
- **The finding.** Write the result into finding F-18, whose groups cause it
  for P30 and W31, or into a finding of its own.

**What finishing looks like:** the share known for the stored default run, the
documents that read the signs corrected, the cause for phi and W32 measured or
stated as open, and the finding written; then this entry deleted.

---

## P-37 — The 3D engine has been seen in one browser, drawn without a graphics card

Under Explain predictions a button named 3D shows the engine as a solid model
that can be turned (`assets/engine-3d.js`, added on 2026-11-15). Its numbers
are tested: the model's corners, where a point lands, which three leaders'
ends are brought forward and that no marker moves. What a browser makes of it
is not. It was looked at in Chromium 153 only, on a machine without a graphics
card, where the browser draws with its own software in the card's place. There
it was driven the way a reader would, 37 checks in all, covering the button,
dragging, the arrow keys, selecting a marker, the slider, both layouts, both
themes, the notes behind the question mark, a walk explanation, the Engine tab
chosen after the model was put there, a phone's width and a browser that
cannot draw it. All 37 passed. That script needs a program this repository
does not depend on, so it is not among the tests. It is not in the repository
at all, and neither are the scripts that measured the words' widths and worked
out in which views a name touches something. They were run from a scratch
folder on 2026-11-15. So the four angles in the playground's README, its
statement that nothing touches while the names show, and the three percentages
and the 174 views below cannot be recomputed from a clone. The counts of
views, 29,160, 2,842 and 293,911, can: `tests/test_examples.py` holds them.

**What is left.**

- **A real graphics card.** The author's own browser is the first. The model
  is drawn in three steps, and the second, the outlines, reads a hidden
  picture back; graphics cards differ most in exactly that.
- **Firefox and Safari.** Neither has drawn it.
- **Another font.** In which views the part names under the engine show was
  set from the widths of the words in Inter, the font that browser draws them
  in. Windows draws them in Segoe UI and a Mac in its own font, and neither
  was at hand. The same working-out was repeated on 2026-11-15 with the widths
  in three fonts that were. In Liberation Sans, which has Arial's widths, the
  thirteen pieces of text come to 94.1% of their width in Inter, and in
  FreeSans to 91.0%; in both nothing touches. In DejaVu Sans they come to
  104.3%, and "Combustor" and the "pressure" beside it touch in 174 of the
  2,842 whole-degree views in which the names show, which is wherever the
  engine is turned by 33 degrees or more. The first view, turned by 32, is the
  last one clear. So a font a few percent wider than Inter is enough for two
  names to meet next to the first view.
- **A dot behind a part.** In a turned view a part that is whole can stand in
  front of a leader's end, as the fan does in front of BPR's in the first
  view. The dot is drawn over that part. Whether such a dot should look
  different, and how, is undecided.
- **A narrow touch screen.** The picture is never narrower than 820 pixels,
  so on a phone it scrolls sideways, and a finger then scrolls it and cannot
  turn it. Whether that needs an answer, and which, is undecided.

**How to check:** open a stored run's explanation under Explain predictions,
choose the Engine tab and press 3D; drag the picture, use the arrow keys and
Home, select a marker, and open the question mark. For the names, measure the
box of each piece of text under the engine in the browser's own font, place
the names and their brackets for a view as `turning()` in
`assets/engine-view.js` does, with `place()` of `assets/engine-3d.js`, and
count two things as touching once they overlap by more than 1.2 of the
drawing's units.

**What finishing looks like:** the model seen in Chrome or Edge, in Firefox
and in Safari on computers with a graphics card, in both themes, with a
picture of each; the names looked at in the fonts of Windows and of a Mac;
what was found wrong fixed; the scripts behind the 37 checks and behind the
figures on the names added to the repository with the command that runs
them, or those figures taken out of the playground's README; the narrow touch
screen and the dots behind a part decided; then this entry deleted.

---

## P-38 — The usual fourteen sensors: what the comparison of 2026-11-30 left out

Since 2026-11-30 `sensor_set: common` trains the network on the fourteen
sensors the other studies this project holds keep, `NRc` in `P15`'s place
(assumption A-44), and sixteen configurations on FD001 have been trained with
it and with the paper's set and compared, paired by seed (finding F-26). What
that comparison does not cover:

- **The correlation graph one sensor apart.** The one test-error difference
  beyond the bar comes from the graph drawn from correlations, whose size
  follows the set's own graph: 46 pairs for the usual set against 41, so the
  twelve shared sensors other than `Nc` are joined differently as well. With
  42 pairs it would be the paper set's 41 and `NRc`–`Nc` on every seed
  (checked by `analysis/scripts/correlation_one_apart.py` in the study's
  folder). Training that graph needs a way to set the number of pairs, which
  `scripts/train.py` does not offer.
- **Enough seeds for two small differences.** The default's difference, −0.192
  cycles, would need 63 seeds to be found four times in five by a paired test
  at 0.05, if it were the true one and its five differences' spread the true
  spread; five cannot tell it from zero. With the recurrent stage under the
  paper's procedure, twenty new seeds put the difference at −0.320 cycles (p =
  0.195), which on the same terms would need 89.
- **The thirteen shared sensors alone.** The usual set's one reliable gain,
  with the window summary, was traced afterwards to `P15`'s rare readings of
  21.60 by holding `P15` at 21.61 in networks trained with it. A network
  trained on the thirteen sensors both sets share, with neither `P15` nor
  `NRc`, would separate dropping `P15` from adding `NRc` by training rather
  than by changing an input; the graph is indexed by fourteen positions, so
  the code would need a way to leave one out.
- **The window summary's earlier figures.** What the window summary is worth
  was measured with the paper's set (assumption A-28), so those figures carry
  engine 25's reading of 21.60, which here costs the paper set's window
  summary 0.811 cycles of test RMSE (13.694 against 12.883 with `P15` held at
  21.61). Whether that entry should say so, and whether its comparison with
  the recurrent stage changes, is the author's call.
- **Other ways of joining `NRc`.** Two readings named beside the choice of how
  `NRc` is joined (assumption A-44) and not trained: `NRc` joined to `Nc`
  alone, and Cao et al.'s whole graph. The second changes most of the
  connections as well as the sensor, so it answers which graph to use rather
  than which sensor.
- **The check of the wiring beyond two configurations.** `nrc_connections:
  like_nc_and_t24` was trained on the default and on the recurrent stage with
  its best pass restored, not on the paper's 200-pass procedure, the
  comparison graphs or the other stages.
- **Explanations not made.** None for the random and rewired graphs, the
  networks with no graph layers, the last reading with the paper's procedure
  or the recurrent stage's comparison graphs; only the walk measurement for
  every pair joined, the correlation graph and the window summary; only
  Shapley values for the convolutional stage.
- **FD002 to FD004.** Only FD001 was run. Where the operating condition
  changes (FD002, FD004) `NRc` departs from `Nc` with `T24` (finding F-25), so
  how `NRc` is joined may matter more there than on FD001.
- **Stages not rerun:** the GRU, the mean and the raw window, and the TCN at
  widths other than 16.
- **The website and the playground show the paper's set only.** The figures,
  the worked examples and the design page draw Table 3 over the paper's
  fourteen, and the playground has no setting for the sensor set, so a run of
  the common set can be trained only from `scripts/train.py`. Such a run is
  listed under its folder's name, which carries `_common`, and its walk
  explanation names its own sensors; nothing else on the site says which set a
  run used.
- **A clean commit.** The comparison's runs were trained from `b30eb80` with
  the option's changes not yet committed; each run keeps them in its
  `code_state`. The option was committed afterwards as `bca9ca1`, which
  should train as the second copy did (finding F-26 says how far it differs);
  five-seed runs of the default with both sets from a clean checkout of it
  would tie the comparison to a commit.

**What finishing looks like:** each item run and written up with the
comparison (finding F-26) or with the choice of how `NRc` is joined
(assumption A-44), or decided against by the author, and this entry deleted.
---

## P-39 — The temporal page's TCN table misses its own check in the sixth decimal

`tests/test_examples_torch.py::test_example_design_model_tutorials[09_temporal.md-30]`
fails, on the committed `b30eb80` as on the working tree (checked on
2026-11-30 from a clean clone of that commit). The table `tcn_trace` in
`docs/learn/09_temporal.md` (its row 2, the column that reads `0.469657`)
was last written in `4efbe64` on 2026-11-15. Running the page's own code gives
0.4696575403, which rounds to 0.469658, and the test allows a gap of 5.1e-7
against 5.4e-7 found. It gives the same value with one thread and with the
default number, so the order in which threads add up is not the cause.
Whether the page or the code changed after the table was printed has not been
checked.

**How to check:** run that test; then compare the page's code blocks with the
version of `models/` that `4efbe64` held.

**What finishing looks like:** the table printed again from the code as it
stands (or the code put back, if it changed by mistake), the test passing, and
this entry deleted.

## P-42 — Two other studies' physical graphs: what the comparison of 2026-12-05 left out

Since 2026-12-04 `--graph zhou` and `--graph ren` train the network on the
physical graphs of Zhou et al. (2027) and Ren et al. (2026), rebuilt on this
project's sensors, and both were set beside Table 3 on FD001, five seeds,
with the default network and the recurrent stage (assumption A-45). What that
comparison does not cover:

- **Why the test engines separate the graphs and the held-back ones do not.**
  With the default network both graphs raise the test RMSE on every seed, by
  1.74 to 3.15 cycles, while the held-back error moves on average by less
  than a third of a cycle either way. Not investigated. The test error scores each test
  engine once, at its last window, and the held-back error every window of 20
  training engines, so a first check is the held-back error at each held-back
  engine's last windows only, and the test error per engine by how much life
  it has left.
- **The reading without `Nc`–`Nf`.** Zhou et al.'s equations do not join the
  two physical speeds; joining them is this project's reading. The graph of
  49 connections without it was not trained.
- **The usual fourteen sensors.** Both studies keep `NRc`, which Zhou et al.'s
  rules join to every other sensor; only the paper's set was trained.
- **The paper's procedure.** The recurrent stage kept its best held-back pass,
  not the weights after 200 passes the paper describes.
- **FD002 to FD004, other stages, explanations.** Only FD001; only the default
  network and the recurrent stage; no explanation was made of any of the six
  runs.
- **The runs are not stored in the repository.** They are in `reports/` on
  the author's computer, under names ending in `d053b4c-dirty` and a time
  between 20261204T173243Z and 20261205T180759Z.

**What finishing looks like:** each item run and written up with the
comparison (assumption A-45), or decided against by the author, and this
entry deleted.

---

## P-45 — Battery cells: the graph layers do not help, and the plating link does not show

The cells now have three nodes, one for each loss
([A-59](assumptions/A-59.md), [A-60](assumptions/A-60.md)). Two things are open.

1. The plating graph does not lower the error (81.7 against 80.4 cycles without
   graph layers).
2. When the negative electrode ends a life, the explanations blame the lithium,
   because LLI counts the lithium that plated.

**How to check:** the tables on [the battery page](resources/battery.md).

**What finishing looks like:** a decision whether LLI should leave out the
plated lithium, so that the network has to take it from LAMNE; if so, the same
five seeds and the same test, written beside these.
