# `graph` — the sensor graph and its adjacency matrix

This folder builds the graph that the neural network passes messages over. The
graph has 14 nodes, one per retained sensor, and its edges say which pairs of
sensors the model may exchange information between directly.

> **The `.py` files here carry one line of description each, and nothing more.**
> All of the explanation lives in this file. The section
> [What each name means](#what-each-name-means) at the end lists every function
> and value the folder offers, and what it gives you back.

## Files

- `__init__.py` — makes the folder a package. No logic.
- `adjacency.py` — the transcribed matrix from the paper, two
  alternative graphs to compare it against (every sensor joined to every
  other, and the sensors joined by how strongly their readings move together),
  the normalisation the network applies before using it, and a report
  describing the graph's shape.
- `controls.py` — two more graphs to compare it against, both drawn at random
  with the paper's 41 connections (46 for the usual fourteen sensors): one
  that keeps only that count, and one that also keeps every sensor's number of
  connections. See
  [Two graphs drawn at random](#two-graphs-drawn-at-random-with-the-papers-41-connections).
- `published.py` — two graphs other turbofan studies draw from engine
  physics, rebuilt on this project's sensors. See
  [Two other studies' physical graphs](#two-other-studies-physical-graphs).
- `battery.py` — the graph of a battery cell's three losses, and the chain of
  14 voltage ranges that came first. See
  [The three losses of a battery cell](#the-three-losses-of-a-battery-cell) and
  [Neighbouring voltage ranges](#neighbouring-voltage-ranges).
- `relations.py` — a label on each connection of the two graphs built for
  stated reasons: on the paper's 41, the step of its construction that joins
  the pair, with where each label comes from; on Zhou et al.'s graph, the
  physical process whose rule joins it. Not in the paper. See
  [Labels for the connections](#labels-for-the-connections) and
  [Labels on Zhou et al.'s graph](#labels-on-zhou-et-als-graph).

## The vocabulary, in one place

- A **graph** is a set of points, called **nodes**, plus a set of connections
  between them, called **edges**. Here each of the 14 sensors is one node. An
  edge between two sensors means "these two measurements are physically
  related, so the model may pass information directly between them".
- An **adjacency matrix** writes a graph down as a table of numbers. For 14
  nodes it is a 14-by-14 table `A` where `A[i, j] = 1` if nodes `i` and `j` are
  joined and `0` otherwise. "Sensor i is related to sensor j" means the same
  thing as "sensor j is related to sensor i", so the matrix is **symmetric** —
  it equals its own mirror image across the diagonal.
- A **Graph Neural Network** (GNN) works by **message passing**: every node
  collects its neighbours' current feature vectors, combines them, and updates
  its own. The adjacency matrix is what defines "neighbour". Stacking three
  such layers, as the paper does, lets information travel up to three edges:
  the first layer reaches direct neighbours, the second reaches neighbours of
  neighbours, the third reaches three steps out.

## Where this graph comes from

A survey of graph networks for this task (Wang et al., 2025, its page 8)
reports that most works build the graph from the data: they join every pair of
sensors and make each connection as strong as the two sensors' readings are
alike, measured by one of six measures, Pearson correlation among them.
(Corrected 2026-10-03: this said most published work builds the graph "usually
by connecting sensors whose readings are strongly correlated", with no source;
the survey describes every pair joined, with strengths from the data. Found by
a review of 2026-10-03 that flagged the sentence as uncited.) Wen et al. (2026)
instead design the graph by hand from engineering knowledge of how a turbofan
engine works, and print the finished matrix as their Table 3. Their five stated
rules are:

1. Sensors at the same physical location in the engine are connected, because
   they measure the same gas at the same point. Example: `P30` and `Ps30`, the
   total and static pressure at the high-pressure compressor outlet.
2. A raw speed is connected to its corrected counterpart, because one is
   computed from the other. Example: `Nf` and `NRf`.
3. Sensors are connected along the path the gas actually takes through the
   engine. Example: the temperature chain `T24` to `T30` to `T50`, following the
   flow from the low-pressure compressor through the high-pressure compressor to
   the low-pressure turbine.
4. Fuel and control quantities are connected to what they influence. Example:
   `phi`, the ratio of fuel flow to static pressure, is connected to the
   temperatures and pressures that burning more fuel changes.
5. Cooling quantities are connected to each other, because together they manage
   the temperature of the turbine section.

`PHYSICS_ADJACENCY_ROWS` in `adjacency.py` is that table transcribed row by row,
exactly as printed. The paper renders the matrix twice — as numbers in Table 3
and as a colour grid in Fig. 3 — and both renderings were checked against the
transcription. All 196 cells agree.

### Two things the paper leaves open

- **The paper's own rule 4 requires an edge its matrix does not contain.** The
  text says `phi` influences `htBleed`, `W31` *and* `W32`, but the `phi`-`W32`
  entry is 0 in Table 3 and in Fig. 3 alike. This code follows the matrix,
  because the matrix is what the model consumes. The conflict is written up in
  `docs/findings/F-07.md` (finding F-07). Findings, in `docs/findings/`, are
  facts established by measurement or by checking the paper; assumptions, in
  `docs/assumptions/`, are choices this project had to make.
- **The paper never prints the normalisation formula.** See the assumptions
  section at the end of this file.

## Normalising the matrix before use

A graph convolution layer does not use the raw matrix `A`. It uses

```
A_hat = D^(-1/2) (A + I) D^(-1/2)
```

Two separate things happen in that formula, both from Kipf and Welling (2017):

- Adding the identity matrix `I` puts a **self-loop** on every node. Without it
  a node would be updated only from its neighbours and would forget its own
  current value.
- Dividing by the square roots of the **degrees** — the number of edges at each
  node, stored on the diagonal of `D` — stops well-connected nodes from
  dominating. Without that scaling, repeatedly summing over neighbours makes
  feature values grow layer after layer and training becomes unstable.

`normalize_adjacency` implements this. It accepts two forms, listed in the
`AdjacencyNormalization` type:

- `"symmetric"` — `D^(-1/2) (A + I) D^(-1/2)`, the form Kipf and Welling define.
  Each edge is divided by the geometric mean of the two degrees it joins, so a
  message between two well-connected sensors is damped more than one between two
  sparsely connected sensors.
- `"row"` — `D^(-1) (A + I)`, which simply averages over each node's own
  neighbourhood. Rows sum to exactly 1, so every node receives the mean of its
  neighbours regardless of how many it has.

Both add self-loops, and both "balance feature aggregation across different node
degrees", which is all the paper says about the matter.

## What the report tells you, and why it matters

`adjacency_report` describes a graph and checks that it is usable. Several of
the things it reports bound what the model can express *before any training
happens*:

- `is_connected` — whether every node can be reached from every other one. A
  graph that is not connected splits the sensors into groups that can never
  exchange information, however many layers the network has.
- `diameter` — the largest number of edges between any two sensors. A network
  with fewer graph convolution layers than the diameter cannot let every pair of
  sensors influence each other, whatever it learns.
- `articulation_points` — sensors whose removal would split the graph in two.
  Every message between the two halves passes through one of them, which makes
  them the natural target of a graph-native explanation.
- `algebraic_connectivity` — the second-smallest eigenvalue of the Laplacian.
  Near zero means the graph nearly falls into two pieces; larger means it is
  well-knit. It is reported as `None` for a disconnected graph, where it is zero
  by definition and says nothing.
- `distance_histogram`, `degrees`, `density`, `n_nodes`, `n_edges`,
  `isolated_nodes`, `is_symmetric`, `has_self_loops` — plain structure.

On the paper's own graph the report gives 41 edges, a diameter of 4, and one
articulation point, `T24`. Those three values are pinned by
`test_example_adjacency_report` in `tests/test_examples.py`, so a change to the
transcribed matrix cannot pass unnoticed.

`pairs_beyond_reach` turns the same idea into a list. One graph convolution
layer moves information one edge, so two sensors further apart than the number
of layers cannot influence each other at all. With the three layers of the
paper's Table 4, on the paper's own graph, four pairs are out of reach.

These numbers come from `networkx`, not from code written here. A
breadth-first search written for one project is tested by that project alone,
and these numbers appear in the thesis. `to_networkx` does the conversion;
it ignores self-loops, because a node is never its own neighbour for the
purpose of counting distance.

## The graph for the usual fourteen sensors

A run can be given a second set of fourteen sensors, the one the other
studies this project holds keep where they name their fourteen: the paper's
list with the corrected core speed `NRc` in
the place of the bypass-duct pressure `P15`
([the sensors folder](../data/sensors/README.md) says why, and why in that
place). Table 3 has no row for `NRc`, because the paper drops that sensor, so
the engineering graph for this set is built from Table 3 in two steps
(assumption A-44).

**First, `P15` goes, with its four connections**, to `T24`, `Nf`, `NRf` and
`BPR`. No other connection changes.

**Second, `NRc` is joined to `Nc` and to every sensor `Nc` is joined to.**
Table 3 joins `Nc` to eight sensors, so `NRc` gets nine connections:

```
Table 3  Nc   joined to  T30, T50, P30, Ps30, phi, htBleed, W31, W32
common   NRc  joined to  T30, T50, P30, Nc, Ps30, phi, htBleed, W31, W32

41 connections - 4 of P15's + 9 of NRc's = 46
```

Why these nine:

- **`NRc`–`Nc` is the paper's second rule.** It joins a physical speed to its
  corrected counterpart, with `Nf` and `NRf` as its example. `NRc` is the
  corrected value of `Nc` in the same way.
- **The other eight follow the pattern both drawn graphs show for a corrected
  speed.** Table 3 joins `NRf` to exactly the sensors it joins `Nf` to, plus
  `Nf`. Cao et al. (2025) draw a graph from the engine's layout over this same
  set of fourteen (their Fig. 3), and in it both corrected speeds follow that
  pattern: `NRf` shares `Nf`'s connections, and `NRc` shares `Nc`'s. The
  reason is physical: a corrected speed is the same spool's speed rescaled by
  the temperature of the air entering it (finding F-25), so what the physical
  speed is related to, the corrected one is too. The eight themselves are
  Table 3's, because this graph keeps Table 3's connections among every
  sensor both sets share.

`build_physics_adjacency("common")` returns this graph and the common set's
names. Its report, beside the paper's:

| | Table 3 | the common set |
|---|---|---|
| connections | 41 | 46 |
| diameter, the largest number of steps between two sensors | 4 | 4 |
| articulation points, sensors whose removal splits the graph | `T24` | `T24` |
| pairs beyond three graph layers | 4: `P15`, `Nf`, `NRf`, `BPR`, each with `W32` | 3: `Nf`, `NRf`, `BPR`, each with `W32` |

### What it does to the graph layers

`NRc` now has exactly `Nc`'s neighbours and `Nc` itself, and Table 3 already
gave `W31` the same. Rescaled by rows, each of the three rows is ten entries of
one tenth at the same ten places:

```
row of NRc:  T30 0.1  T50 0.1  NRc 0.1  P30 0.1  Nc 0.1  Ps30 0.1  phi 0.1  htBleed 0.1  W31 0.1  W32 0.1
row of Nc:   the same ten entries
row of W31:  the same ten entries
```

So a graph layer gives `NRc`, `Nc` and `W31` exactly the same numbers. Every
other sensor joined to them gives the three the same weight in its own row, one
over its own number of connections plus one: `T50`, with five connections, a
sixth to each, and `P30`, with eight, a ninth. So it too receives only their
total, a sixth or a ninth of it. The layers see the three only as that total,
the way the paper's graph shows them `P15`, `Nf`, `NRf` and `BPR` (finding
F-18, which explains what this does to training). Swapping the readings of
`NRc` and `Nc` changes nothing any sensor receives;
`test_example_the_common_sets_graph_hands_nrc_nc_and_w31_to_the_graph_layers_as_one_total`
in `tests/test_examples.py` shows it on engine 1's last test window.

### A check of the wiring: `NRc` joined to `T24` as well

The data's `NRc` is `Nc` corrected by `T24`, the temperature at the
low-pressure compressor's outlet (finding F-25), and the paper's second rule
speaks of "inlet temperature conditions". Neither drawn graph joins a corrected
speed to its temperature: Table 3 cannot, since `NRf`'s, `T2`, is not one of
its sensors, and Cao et al. have both `NRc` and `T24` and do not join them.
So the common set's graph leaves that connection out, and
`build_physics_adjacency("common", "like_nc_and_t24")`, the setting
`nrc_connections: like_nc_and_t24`, adds it, only to measure how much the
choice matters. With it the graph has 47 connections; `NRc` leaves the group
of `Nc` and `W31`, which stays a group of two; and the diameter falls from 4
to 3, so no pair of sensors is beyond three graph layers.

### The comparison graphs follow the set

Every other graph is built over the set's fourteen sensors too. The all-joined
graph joins all 91 pairs. The random graph draws as many connections as the
set's engineering graph has, 46 (47 for the check); the rewired graph keeps
every sensor's number of connections in it; and the correlation graph keeps
that many of the most strongly correlated pairs. `build_random_adjacency` and
`build_rewired_adjacency` take `sensor_set=` for the names and the default
graph, and the pipeline hands them the engineering graph it built, so they
follow the check's wiring as well.

## The graph built from the data instead

The paper claims, in its Conclusions, that its hand-designed graph captures
"authentic sensor relationships beyond data-driven correlations". It describes
no graph built from correlations to check that against, and never says what
replaced its graph in the "without physics prior" experiment (below). The only
graphs it draws from data are the pictures of its explanation in Figs. 9 and
10: their colours and line weights come from how much each sensor moved the
prediction, and the network never uses them. (Corrected 2026-10-03: this said the paper never builds a
correlation graph, which is more than its text can show. Found by a review that
day that flagged the sentence as unsupported.)
`build_correlation_adjacency` builds one,
so that claim can be measured: the configuration setting `graph: correlation`
trains the same network on it.

**What correlation measures.** The Pearson correlation coefficient says how
closely two quantities follow a straight line: -1 means one rises exactly as
the other falls, 0 means no straight-line relationship, +1 means they rise and
fall together. The paper itself uses it, for a different job: its Section 3.2.2
uses it to decide which sensors to keep at all. Here the absolute value is
used, because a strong inverse relationship is as much a relationship as a
strong direct one.

**Two ways to turn correlations into edges**, and the function takes exactly
one of them:

- `threshold=` joins every pair whose correlation reaches a cut-off.
- `n_edges=` joins the given number of most strongly correlated pairs.

**Why the network is given the second, with 41 edges.** A cut-off lets the
number of edges float, and on FD001 it floats to a graph that cannot test
anything. Measured on the 80 training engines of `config/fd001.yaml`:

| Cut-off | Edges | Sensors joined to nothing | The rest |
|---|---|---|---|
| 0.5, 0.6 or 0.7 | 66 | `P15`, `Nc` | all 12 joined to each other |
| 0.8 | 62 | `P15`, `Nc` | 12, not all joined |
| 0.85 | 42 | `P15`, `Nc` | 12, not all joined |
| 0.9 | 12 | `T24`, `T30`, `P15`, `Nc`, `htBleed` | 7 in the largest group |

Between 0.5 and 0.7 twelve sensors are all joined to each other. After the
rescaling described above, every one of those twelve rows becomes the same
average of the same twelve sensors, so the first graph layer gives all twelve
identical numbers — the same flattening the every-sensor-joined graph causes.
Comparing that graph with the paper's would measure how many edges each has,
not whether the engineering knowledge chose better ones. Fixing the count at
41, the paper's own, leaves *which* pairs are joined as the only difference.

On the five seeds' training engines the 41-edge graph shares 17 or 18 of its
edges with the paper's graph, and leaves `P15` and `Nc` joined to nothing on
every one of them, so in that network those two sensors only ever see
themselves (assumption A-27 records all of this).

**It must be built from the training engines only.** Correlations measured on
held-back or test engines would let those engines help decide the model, for
the same reason the scaling statistics are computed on training engines only.
The pipeline measures them on the training engines' rows after smoothing and
rescaling, and `tests/test_pipeline.py` checks that the graph it hands over is
exactly the one built from those rows. Because each seed holds back different
engines, each seed can be given a slightly different graph.

## Two graphs drawn at random, with the paper's 41 connections

**The question they answer.** The paper's "without physics prior" experiment
takes the engineering knowledge out to see what it was worth. This project's
stand-in for it, every sensor joined to every other, takes out more than that:
after the rescaling every sensor receives the same average of all fourteen, so
the network is handed one number where Table 3 hands it eight (assumption
A-19). The correlation graph above keeps the count of 41 but lets the data
choose the pairs, so it puts another kind of knowledge in place of the
engineer's rather than none. The audit of 2026-09-08 asked for the control
between the two: a graph with Table 3's 41 connections whose pairs carry no
information at all. `controls.py` builds two such graphs, and the settings
`graph: random` and `graph: rewired` train the same network on them. Neither
has been trained yet; the commands that will train them, and in time their
results, are in the log's entry on these two graphs (assumption A-41).

**One word first.** A sensor's **degree** is its number of connections. In
Table 3:

| T24 | T30 | T50 | P15 | P30 | Nf | Nc | Ps30 | phi | NRf | BPR | htBleed | W31 | W32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 7 | 8 | 4 | 4 | 7 | 4 | 8 | 7 | 6 | 4 | 4 | 7 | 8 | 4 |

They add up to 82, twice 41, because every connection is counted once at each
of its two ends.

### `build_random_adjacency`: only the count is kept

Fourteen sensors can be paired in 14 × 13 / 2 = 91 ways. The function picks 41
of those 91 pairs, every set of 41 as likely as any other, and joins them.
Nothing else is held: on seed 42, `P30` gets 11 connections where Table 3
gives it 7. Each picked pair is one of Table 3's with chance 41/91, so on
average 41 × 41 / 91 = 18.5 of the 41 coincide with the engineer's; on seeds
42 to 46 it is 16 to 20.

### `build_rewired_adjacency`: every sensor's degree is kept too

It starts from Table 3 and repeats one step, a **swap**: take two connections
and exchange their second ends. With two real connections of Table 3:

```
before   P15–Nf    T50–W32        P15 4   Nf 4   T50 4   W32 4
after    P15–W32   T50–Nf         P15 4   Nf 4   T50 4   W32 4
```

Each of the four sensors loses one connection and gains one, so every degree
stays what it was, and so does the count of 41. A swap is refused when it would
join a sensor to itself, or join a pair that is joined already: `T24–T30` with
`T50–W32` would give `T24–W32` and `T30–T50`, and `T30–T50` is in Table 3.
`swap_ends` is that one step; which two connections to try, and which end goes
where, are drawn at random, every choice as likely as any other.

After the 4,000 proposed swaps of seed 42, every degree is still Table 3's and
19 of the 41 connections are ones the engineer drew. `Nf–NRf`, a fan speed and
the corrected speed computed from it, is not among them.

**Why a refused swap still counts as a step.** The aim is that every graph with
Table 3's degrees is equally likely to come out. Counted this way, a step from
a graph G to a graph H is exactly as likely as the step from H back to G. A
step makes one of 41 × 41 × 2 equally likely choices: a first connection, a
second (picking the same one twice is allowed, and changes nothing), and which
way to cross them. Either way exactly two of those choices make the step: the
same two connections, taken in either order, crossed the one way that gives
the other graph. A process with that
property, run long enough, spends the same share of its time in every graph it
can reach. Retrying a refused proposal until one is accepted would break the
balance: a graph from which few swaps are allowed would hand each of them a
large chance and a graph from which many are allowed a small one, and the
process would end up in graphs in proportion to how many swaps they allow.
That every graph with these degrees can be reached by swaps at all is a
standard property of this kind of swap; this project has not checked it against
a source.

**How many proposals are enough** is a matter of measurement, because the equal
chances hold only in the long run. Two counts that start far from where a
random graph sits were followed over seeds 0 to 2,999: how many connections
the graph shares with Table 3, which starts at 41, and how many **triangles**
it has, sets of three sensors each joined to the other two, which starts at
Table 3's 56. Means over the 3,000 seeds, with the uncertainty of each mean in
brackets:

| Proposed swaps | Shared with Table 3 | Triangles |
|---|---|---|
| 100 | 23.527 (0.041) | 32.490 (0.044) |
| 200 | 22.184 (0.039) | 32.173 (0.044) |
| 400 | 22.055 (0.039) | 32.091 (0.044) |
| 800 | 22.041 (0.039) | 32.117 (0.044) |
| 1,600 | 22.082 (0.039) | 32.190 (0.044) |
| 4,000 | 22.074 (0.039) | 32.228 (0.044) |
| 16,000 | 22.099 (0.039) | 32.188 (0.044) |

The uncertainty in brackets is how far a mean of 3,000 draws typically lands
from the long-run value. From 400 proposals on, no row differs from the next by
more than 0.08, about what two means each uncertain by 0.04 differ by through
chance alone. The rewiring proposes ten times that, 4,000
(`REWIRING_PROPOSALS`); on seeds 42 to 46 between 858 and 930 of them are
accepted. Each accepted swap replaces two of the 41 connections, so on average
each connection is replaced 42 to 45 times (2 × 858 / 41 = 41.9 and
2 × 930 / 41 = 45.4).

### Both are kept in one piece

Table 3 joins all fourteen sensors into one piece, so that every sensor can
reach every other along connections (checked when `adjacency.py` is imported).
A control should differ from it in which pairs are joined, not also in whether
some sensors can never exchange anything, so a random draw that falls into more
than one piece is thrown away and drawn again, and a rewiring that does is
carried on for another 4,000 proposals.

It rarely happens. With four sensors and three connections there are
C(6, 3) = 20 graphs; 4 of them are triangles that leave the fourth sensor
alone, so one draw in five falls apart. With fourteen sensors and 41
connections, counting every one of the C(91, 41) graphs, 0.259 % fall apart,
about one draw in 386, and in nearly all of them (99.96 %) one sensor is joined
to nothing. Drawn 100,000 times with nothing redrawn, 254 fell apart, every one
of them by leaving a sensor alone; of seeds 0, 1, 2, … the first is 254, with
`W31` alone. Of 20,000 rewirings, none fell apart.

### One graph per seed

Both graphs are drawn from the seed the data is prepared under. By default
every seed holds back its own engines, so each of a five-seed run's seeds gets
its own graph; with `--fixed-split` one graph serves every seed. The graph does
not take the seed's random numbers straight from the seed: NumPy's generator is
started from the pair (seed, 1), because the seed alone already starts the
generator that picks the held-back engines, and sharing it would make the
graph and the split two readings of the same numbers.

One graph per seed is the default because graphs drawn the same way differ from
one another, so a single draw would answer a question about that draw alone —
the reason one seed is not a result either. Paired by seed with Table 3, each
seed then sets the engineer's graph beside a fresh draw, and the spread over
the five seeds includes how much the draws differ. Each seed folder of a run
records its graph in `graph.json`, connection by connection, with the seed it
was drawn from.

### What else changes when the knowledge goes

On the five seeds a run trains, against Table 3:

| Graph | Shared with Table 3 | Fewest and most connections | Largest distance | Pairs out of reach of three layers | Independent rows after rescaling |
|---|---|---|---|---|---|
| Table 3 | 41 | 4 to 8 | 4 | 4 | 8 |
| random, seeds 42 to 46 | 16 to 20 | 2 to 11 | 2 or 3 | 0 | 14 |
| rewired, seeds 42 to 46 | 19 to 25 | 4 to 8 | 3 | 0 | 14 |

"Independent rows" counts the rows of the rescaled table that cannot be built
by adding up multiples of the others. Table 3's 8 come from its groups of
sensors with exactly the same connections, which the network cannot tell apart
(finding F-18); every graph drawn here has 14, and brings every pair of
sensors within reach of the paper's three graph layers. Those limits are part
of the engineer's design — sensors at one place in the engine share their
connections — so taking the knowledge out takes them out too. A difference
between Table 3 and either control therefore cannot say which of the three
made it: the particular pairs, the groups, or the reach.

## Two other studies' physical graphs

Table 3 is one engineer's reading of which sensors belong together. Two other
studies of the same NASA engines write down their own, and both can be rebuilt
on this project's fourteen sensors. Training the network on each, with
nothing else changed, asks whether the paper's choice of connections matters
for the error, or whether another physical reading does as well or better.
How each paper was read is this project's choice, recorded with the
measurements (assumption A-45).

**Zhou et al. (2027)** give rules, not a matrix (their Table 2 and Equations
2 to 16). Each variable has a "coupling set", the variables that act on it
directly, and two variables are joined when either is in the other's set.
On the paper's sensors the rules come down to:

- the three shaft speeds the paper keeps, `Nc`, `Nf` and `NRf`, joined to
  every other sensor and to each other: 3 × 11 + 3 = 36 connections;
- `T30` to `T24` and `P30` (the compressor raises both);
- `Ps30` to `P30`, `phi` to `Ps30` (phi is fuel flow divided by `Ps30`),
  `P15` to `BPR`;
- each bleed sensor, `htBleed`, `W31` and `W32`, to `T30`, `P30` and `Ps30`.

That is 50 connections, 26 of them also in Table 3. `T50` ends up joined to
the three speeds only, because its coupling set names `T48` and `P50`, which
C-MAPSS does not record. Built by `build_zhou_adjacency`.

Zhou et al. use the same rules on N-CMAPSS, with that dataset's own variables
(their page 5), so `build_zhou_adjacency("ncmapss")` draws the graph for its
18 inputs (assumption A-50). There the rules come down to:

- the six operating inputs of their Eq. 3, altitude, Mach number, throttle,
  `Wf`, `T2` and `P2`, each joined to the 12 other inputs and never to one
  another: 6 × 12 = 72 connections;
- `Nf` and `Nc` joined to the other 10 inputs and to each other: 21 more;
- from the coupling sets, `T24` to `P21` and `P24`, `T30` to `T24` and `P24`,
  `T48` to `P40`, `T50` to `T48` and `P50`, `P24` to `P21`, and `P50` to
  `P40`: 9 more.

That is 102 of the 153 possible connections. N-CMAPSS does not measure `P30`
or `T40`, so the chains that run through them are cut, and `Ps30`, `P40` and
`P15` are joined only to the operating inputs and the speeds.

**Ren et al. (2026)** never use physics to decide connections: in their
network two sensors are joined when their readings in the current window are
correlated strongly enough. Physics enters as a table, their Fig. 2, that
multiplies each joined pair by 1.4 if they consider the two physically coupled
and by 0.9 if not. Taking the 1.4 pairs as the connections is this project's
reading, not their method. Read cell by cell from the figure, it joins 55
pairs of the paper's sensors, 27 of them also in Table 3, and 61 of the usual
fourteen, the same 61 their Fig. 3(b) shows for FD001. `phi` is joined to
every sensor, as are the speeds except among themselves: `Nf`–`Nc`,
`Nf`–`NRc` and `Nc`–`NRf` are among the light cells. Built by
`build_ren_prior_adjacency`.

A worked example, in `tests/test_published_graphs.py`: after rescaling by row
(each sensor keeps an equal share of itself and of every neighbour), `T30`
has 8 neighbours under Table 3 and under Zhou's rules, so it keeps 1/9 =
0.1111 of itself. Only 5 of those neighbours are the same: `Nc`, `P30`,
`T24`, `W31` and `htBleed`. Table 3 alone adds `T50`, `phi` and `Ps30`;
Zhou's rules alone add `Nf`, `NRf` and `W32`. Under Ren's pairs it has 7 and keeps 1/8 = 0.125.

## The three losses of a battery cell

A battery cell loses capacity because three things shrink: its lithium (LLI),
its positive electrode (LAMPE) and its negative electrode (LAMNE). Each is one
node ([A-59](../../../docs/assumptions/A-59.md)). `build_plating_adjacency` in
`battery.py` joins LAMNE to the other two, because the simulation's equations
for lithium plating do:

- **LLI and LAMNE.** When the negative electrode has become too small, lithium
  settles on it as metal, and part of that lithium is lost.
- **LAMPE and LAMNE.** The positive electrode's loss moves the point at which
  this starts.

LLI and LAMPE do not act on each other in those equations, so they are not
joined. Joining all three would also make the nodes useless: rescaled row by
row, every node would get the same average, and after one layer all three would
carry the same number ([A-60](../../../docs/assumptions/A-60.md)).

## Neighbouring voltage ranges

This was the battery cells' first graph. It is kept for its stored runs.

The battery cells have no sensors to place on an engine. Their 14 graph nodes
are the charge a cell stores in 14 neighbouring voltage ranges
([A-54](../../../docs/assumptions/A-54.md)). `build_voltage_adjacency` in
`battery.py` joins each range to the next one up and the next one down, 13
connections in a chain. When ageing shifts the charge curve, charge can leave a
range only across a border it shares with a neighbour, and the graph joins
exactly those pairs ([A-56](../../../docs/assumptions/A-56.md)). It describes
the curve, not a mechanism, and it is built without the losses the
explanations are checked against.

## Labels for the connections

The paper builds its graph in five steps, but the matrix it prints is only
zeros and ones (Wen et al., 2026, Section 2.3.1, p. 5, and Table 3). From it
nobody can tell whether `T24` and `Nf` are joined because they sit at one
station, because one is corrected by the other, or for another of the five
reasons, and the network cannot tell either: every connection is the same 1.
`relations.py` writes one of the five steps on each of the 41 connections, so
that the graph layers with labelled connections in `models/` can treat each
kind of connection differently (`models/README.md`, "Graph layers with
labelled connections"). The labelling is this project's addition, and so are
24 of the 41 labels (assumption A-46).

### Where each label comes from

Seventeen connections are pairs the paper itself gives as an example of a
step, and they get that step. The other 24 have no example; this project chose
their step, for the reason given beside each group. Where a sensor is measured
is taken from the paper's Table 2 and the dataset paper's Table 2 (Saxena et
al., 2008, p. 3).

| Step | Connections | Where the label comes from |
|---|---|---|
| 1. Same station | `P30`–`Ps30` | The paper's example: both at the high-pressure compressor (HPC) outlet (Wen et al., 2026, Section 2.3.1). |
| 1. Same station | `T30`–`P30`, `T30`–`Ps30` | This project: `T30` is measured at the HPC outlet too (assumption A-46). |
| 2. Speed correction | `Nf`–`NRf` | The paper's example: `NRf` is derived from `Nf` and the inlet temperature. |
| 3. Thermodynamic process | `T24`–`T30`, `T30`–`T50` | The paper's example: the temperature chain `T24`, `T30`, `T50`. |
| 3. Thermodynamic process | `P15`–`Nf`, `P15`–`NRf`, `P15`–`BPR`, `Nf`–`BPR`, `NRf`–`BPR` | The paper's example: pressure connections between `P15`, `Nf`, `NRf` and `BPR`. |
| 3. Thermodynamic process | `T24` with `P15`, `Nf`, `NRf`, `BPR`, `P30`, `Ps30` | This project: `T24` is read at the outlet of the low-pressure compressor (LPC), which turns on one shaft with the fan and delivers its air to the HPC (Saxena et al., 2008, Figs. 1 and 2, p. 2) (assumption A-46). |
| 3. Thermodynamic process | `Nc` with `T30`, `P30`, `Ps30`, `T50` | This project: `Nc` is the speed of the shaft carrying the HPC and the high-pressure turbine (HPT) (Saxena et al., 2008, Fig. 1, p. 2); `T30`, `P30` and `Ps30` are read at that compressor's outlet, `T50` downstream of the HPT (assumption A-46). |
| 3. Thermodynamic process | `Nc` with `htBleed`, `W31`, `W32` | This project: the bleed and the coolant flows are air taken from the HPC (Zhou et al., 2027, p. 6) (assumption A-46). |
| 4. Combustion and control | `phi` with `T30`, `P30`, `Ps30`, `htBleed`, `W31` | The paper's example: `phi` influences `T30`, `P30` and `Ps30` and, after them, `htBleed`, `W31` and `W32`. |
| 4. Combustion and control | `Nc`–`phi` | This project: the fuel burnt drives the HPT (Saxena et al., 2008, Fig. 2, p. 2), and with it the shaft whose speed is `Nc` (assumption A-46). |
| 4. Combustion and control | `T30`, `P30`, `Ps30` each with `htBleed` and `W31` | This project: the second link of the paper's example, from the three sensors `phi` acts on to the bleed and the coolant flow; Zhou et al. (2027, Eq. 16, p. 6) join the bleed variables to exactly these three (assumption A-46). |
| 5. Cooling | `htBleed`–`W31`, `htBleed`–`W32`, `W31`–`W32` | The paper's example: the three keep the turbine section's temperature managed. |
| 5. Cooling | `T50`–`W31`, `T50`–`W32` | This project: `T50` is read at the outlet of the low-pressure turbine, in that turbine section; `W31` and `W32` are the coolant bleeds of the two turbines (Saxena et al., 2008, Table 2, p. 3) (assumption A-46). |

Three cases needed a rule:

- **A pair named under two steps.** `Nf`–`NRf` is the example of speed
  correction and is also among the pressure connections of the thermodynamic
  process. It takes the earlier step, which names it on its own.
- **A pair the paper names but does not join.** The fourth step's example
  also names `phi`–`W32`, which is 0 in Table 3 (finding F-07). With no
  connection there is nothing to label, and none is added.
- **A wider reading of the first step.** The check of the paper's rules
  against its matrix also counts `P15`–`BPR` and `W31`–`W32` as pairs at one
  station (finding F-07). The paper names them under the third and the fifth
  step, and they keep those.

Counted by step: same station 3, speed correction 1, thermodynamic process 20,
combustion and control 12, cooling 5. Each of these 41 is written in
`EDGE_LABELS` with its step and with `"paper"` or `"A-46"` as its source, and
`relations.py` checks, each time it is loaded, that the labels cover exactly
the connections of Table 3, once each.

### A sensor's tie to itself

The rescaling above adds each sensor's own numbers to what it receives (the 1
put on the diagonal). That tie gets a label of its own, as Schlichtkrull et
al. (2018, Section 2.1) give a node's own representation a weight matrix of
its own. A label is stored as a number: 0 for the tie to itself, 1 to 5 for
the five steps in the paper's order (1 same station, 2 speed correction, 3
thermodynamic process, 4 combustion and control, 5 cooling), and -1 for a pair
the graph does not join.

### A worked example: `P15` and `Nf`

`relation_table(PAPER_SENSOR_SYMBOLS)` gives the label of every pair as a
14-by-14 grid. `P15` and `Nf` are joined to the same sensors, `T24`, `NRf`,
`BPR` and each other, so after rescaling by row both rows hold 0.2 in the same
five places. Their rows of labels, in those five places:

```text
            T24   P15   Nf   NRf   BPR      every other column
P15          3     0     3     3     3      -1
Nf           3     3     0     2     3      -1
```

`P15` is joined to all four by the thermodynamic process (3) and to itself
(0). `Nf` is joined to `NRf` by speed correction (2), the paper's own example,
to `P15`, `T24` and `BPR` by the thermodynamic process, and to itself. The
rows of the rescaled graph are the same; the rows of labels are not, and that
is what lets a labelled graph layer give the two sensors different outputs.
`models/README.md` follows these two rows through the first layer with real
numbers.

### What a run records, and what refuses the labels

- **A run with labelled graph layers lists every label.** `summary.json` holds
  `edge_labels`, one entry per connection, such as
  `["P30", "Ps30", "same_station", "paper"]`, written by `edge_label_record`.
- **The labels are saved with the network.** Each labelled graph layer keeps
  its grid of labels inside the network, so the grid is stored with the
  learned numbers. Loading a stored run compares that grid with the one
  `relations.py` gives now and refuses the run, naming the pairs whose label
  changed, if they differ (`training/stored.py`).
- **Only the paper's sensors on the paper's graph, or Zhou et al.'s graph.**
  The paper's labels belong to the connections of Table 3. The common sensor
  set has `NRc`, which Table 3 has no row for, and every other graph but
  Zhou et al.'s joins pairs that carry no label, so `rgcn_refusal` returns a
  sentence saying which, and `scripts/train.py` and the playground refuse the
  run with it. Zhou et al.'s graph carries its own labels on every sensor set,
  described next.

### Labels on Zhou et al.'s graph

Zhou et al. (2027) say why each pair of engine variables is joined: every
rule of theirs is written under one of five physical processes (their
Section 3.1.1, pages 5 and 6), which their Table 2 sums up. On their graph,
drawn by `build_zhou_adjacency`, a connection's label is the process whose
rule joins the pair (assumption A-51):

| Label | Process | Which pairs |
|---|---|---|
| 1 | operating condition | an operating input of their Eq. 3 (altitude, Mach number, throttle, `Wf`, `T2`, `P2`) with any variable that is not one |
| 2 | mechanical transmission | otherwise, a shaft speed of their Eq. 5 with any variable, and `phi`–`Ps30` (their Eq. 8) |
| 3 | temperature evolution | a temperature with the members of its coupling set (their Eq. 13) |
| 4 | pressure evolution | a pressure with the members of its coupling set, `P15`–`BPR` included (their Eq. 15) |
| 5 | bleed air | `htBleed`, `W31` or `W32` with `T30`, `P30` or `Ps30` (their Eq. 16) |

The operating inputs come first because Zhou et al. list them in every
coupling set only to restate their Eq. 4, and Table 2 puts their connections
under the operating condition alone; the same holds for the shaft speeds and
mechanical transmission. `zhou_process`, in `published.py`, applies these rules
to one pair; `build_zhou_adjacency` joins exactly the pairs it gives a process
to, so the graph and its labels cannot disagree, and `relations.py` checks
this for every sensor set each time it is loaded.

A worked example, from N-CMAPSS's 18 inputs: `T24` is joined to 11 others.
The six operating inputs, `alt`, `Mach`, `TRA`, `T2`, `Wf` and `P2`, give
label 1. The shaft speeds `Nf` and `Nc` give label 2. `P21` and `P24`, which
their Eq. 13 lists in `T24`'s own coupling set, and `T30`, whose set lists
`T24`, give label 3. No pressure's coupling set lists `T24`, so no connection
of `T24` has label 4. With its tie to itself, label 0, `T24`'s row of labels
holds four kinds. `tests/test_relations.py` checks a pair of each kind against
the paper's equations.

Counted by label, on each sensor set:

| Sensor set | 1 | 2 | 3 | 4 | 5 | All |
|---|---|---|---|---|---|---|
| N-CMAPSS's 18 inputs | 72 | 21 | 7 | 2 | 0 | 102 |
| The paper's 14 | 0 | 37 | 2 | 2 | 9 | 50 |
| The usual 14 | 0 | 47 | 2 | 1 | 9 | 59 |

A label with no connection, such as bleed air on N-CMAPSS, still has its
table of multipliers in each labelled graph layer; that table multiplies only
zeros, so it receives no gradient and keeps its starting values. Zhou et al.
themselves join the five processes into one graph with one table of
multipliers for what a node receives (their Eq. 24); giving each process its
own is this project's choice.

## Traps
- **The transcription is checked when the module is imported.** The bottom of
  `adjacency.py` asserts that the matrix is 14-by-14, symmetric, zero on the
  diagonal, and connected. A silent transcription error would corrupt every
  downstream result while leaving the code apparently working, so it is caught
  at import rather than left to a test that might not be run.
- **`normalize_adjacency` rejects an asymmetric matrix.** An asymmetric matrix
  would mean sensor i is a neighbour of j but not the other way round, which the
  symmetric normalisation formula does not support.
- **A random or rewired graph follows the seed the data is prepared under, not
  the seed the network is trained under.** The two are the same unless
  `--fixed-split` is given, which holds one graph for every seed. That needs
  engines held back: with none, `scripts/train.py` prepares every seed under
  its own seed whatever `--fixed-split` says, so the one graph the option asks
  for could not be given, and each seed would get a graph of its own. The
  script therefore refuses `--fixed-split` with these two graphs when nothing
  is held back, rather than quietly ignoring the option. Such a run, had it been
  allowed, could still be reloaded: the reload rebuilds each seed under its own
  seed too, so it draws the same graphs.

## Judgement calls made in this folder

All eight are recorded in full in `docs/assumptions/`.

- **Which step joins each connection.** The paper gives an example for each of
  its five steps and labels no connection. The 17 connections its examples
  name get that step; the other 24 get the step this project reads as joining
  them, each with its reason, argued above (assumption A-46).

- **Which process labels each connection of Zhou et al.'s graph.** The process
  under which the rule that joins the pair is written, the operating inputs
  first and the shaft speeds next; using the five processes as kinds of
  connection with their own multipliers is this project's (assumption A-51).

- **How two other studies' physical graphs are read.** Zhou et al.'s rules
  are applied to the sensors C-MAPSS records, with the shaft speeds joined to
  each other; Ren et al.'s pairs weighted up are used as connections, which
  in their network they never are. Argued above (assumption A-45). On
  N-CMAPSS the same rules join the operating inputs of their Eq. 3 to every
  other input, not to one another (assumption A-50).

- **How `NRc` is joined in the graph for the usual fourteen sensors.** Table 3
  has no row for it. It is joined to `Nc` and to every sensor `Nc` is joined
  to, the pattern both drawn graphs show for a corrected speed, and its
  connection to `T24` is trained only as a check, argued above (assumption
  A-44).

- **What the "without physics prior" experiment replaces the graph with.** The
  paper names that experiment — an ablation, meaning a run with one part
  removed to see what it was worth; here the part is the engineering knowledge,
  with the rest of the architecture unchanged — but never says what matrix
  takes the hand-designed one's place. A graph with no edges would remove the
  sensors' exchange of information itself, which the paper already reports
  separately as "without GCN", so `build_fully_connected_adjacency` uses a
  complete graph instead: every sensor joined to every other (assumption A-19).
- **How the data-driven graph is built.** The paper describes none for its
  network, so the rule — the 41 most strongly correlated pairs on the training
  engines — is a choice, argued above (assumption A-27). (Corrected 2026-10-03:
  this said the paper never builds one. Found by a review that day that flagged
  the sentence as unsupported.)
- **How the two random graphs are drawn.** The paper describes neither. One graph
  per seed, from a generator of its own; every set of 41 pairs equally likely,
  or every graph with Table 3's degrees equally likely in the long run, reached
  by 4,000 proposed swaps with refused ones counted; and drawn again when the
  sensors fall into more than one piece. Argued above (assumption A-41).
- **Which normalisation formula to use.** The paper's Equation 8 says only that
  "A denotes the normalized adjacency matrix incorporating self-loops" and that
  the normalisation "ensures stable gradient propagation and balanced feature
  aggregation across different node degrees". The formula itself is never
  printed, and both the symmetric and the row form fit that description. The
  default of `normalize_adjacency` is the symmetric form, because it is the one
  Kipf and Welling (2017) define for this kind of layer. (Corrected
  2026-10-02: this said "the layer the paper cites"; Wen et al. do not cite
  Kipf and Welling, as assumption A-12 records. Found when the cited papers
  were collected into `docs/references/` and checked against the places that
  cite them.) The project's own configuration default
  is the row form, set in `config.py`, not here; read the entry before quoting
  either, because it has been re-measured since (assumption A-21).

## References

- Corso, G., Stark, H., Jegelka, S., Jaakkola, T., & Barzilay, R. (2024). Graph
  neural networks. *Nature Reviews Methods Primers*, 4, 17.
  https://doi.org/10.1038/s43586-024-00294-7
- Kipf, T. N., & Welling, M. (2017). Semi-supervised classification with graph
  convolutional networks. *International Conference on Learning Representations
  (ICLR)*. https://arxiv.org/abs/1609.02907
- Ren, S., Han, D., Li, Z., Zheng, C., Zhang, L., & Tang, Q. (2026). A
  knowledge-enhanced spatiotemporal framework for remaining useful life
  prediction of aero-engines. *Applied Sciences*, 16(15), 7419.
  https://doi.org/10.3390/app16157419
- Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). Damage propagation
  modeling for aircraft engine run-to-failure simulation. In *2008
  International Conference on Prognostics and Health Management* (pp. 1–9).
  IEEE. https://doi.org/10.1109/PHM.2008.4711414
- Schlichtkrull, M., Kipf, T. N., Bloem, P., van den Berg, R., Titov, I., &
  Welling, M. (2018). Modeling relational data with graph convolutional
  networks. In *The Semantic Web: 15th International Conference, ESWC 2018*
  (Lecture Notes in Computer Science, Vol. 10843, pp. 593–607). Springer.
  https://doi.org/10.1007/978-3-319-93417-4_38
- Wen, J.-R., Liang, C.-J., Choy, Y.-S., Fei, C.-W., Li, J., & Keshtegar, B.
  (2026). Explainable spatiotemporal graph neutral network with dynamic SHAP
  enhancement for aeroengine RUL prediction. *Aerospace Science and Technology*,
  168, 110875. https://doi.org/10.1016/j.ast.2025.110875
- Zhou, M., Li, Y., Liu, W., Ma, X., & Xu, Z. (2027). Uncertainty-coupled
  degradation with operating condition matching network for aero-engine
  remaining useful life prediction. *Reliability Engineering & System Safety*,
  277, 113138. https://doi.org/10.1016/j.ress.2026.113138

## What each name means

Everything `adjacency.py`, `controls.py`, `published.py` and `relations.py` offer.

| Name | What it is |
|---|---|
| `build_physics_adjacency(sensor_set="paper", nrc_connections="like_nc")` | Returns the engineering graph and the sensor name of each row: a 14-by-14 grid of zeros and ones with zeros down the diagonal, and the 14 names in order. By default the paper's own, Table 3; with `"common"`, the graph for the usual fourteen described above, and with `"like_nc_and_t24"` as well, its check. Refuses the check with the paper's set, which has no `NRc`. |
| `build_fully_connected_adjacency(n_nodes=14, sensor_set="paper")` | Returns a graph where every sensor is joined to every other, for the comparison described above, named by the set's sensors. Same pair of return values. |
| `build_correlation_adjacency(frame, sensor_columns, threshold=None, n_edges=None)` | Builds a graph from data instead. Give exactly one rule: `threshold` joins every pair whose absolute correlation reaches it; `n_edges` joins that many of the most strongly correlated pairs, ties going to the pair that comes first in sensor order. A sensor whose readings never change counts as correlated with nothing. **Training data only.** Same pair of return values. |
| `normalize_adjacency(matrix, add_self_loops=True, method="symmetric")` | Rescales a graph for the network, in one of the two forms above. Rejects a matrix that is not square or not symmetric, and one where a node has nothing joined to it. Set `add_self_loops=False` only to demonstrate what the self-loops do; the network needs them. |
| `adjacency_report(matrix, symbols)` | Measures a graph. Returns the dictionary described above. |
| `connections_of(matrix)` | Returns every connection once as the two sensor positions it joins, with the lower position first. |
| `pairs_beyond_reach(matrix, symbols, n_layers)` | The sensor pairs too far apart for that many layers to connect, as `(name, name, distance)`, sorted by distance and then by name. Empty when every pair is within reach. |
| `adjacency_to_frame(matrix, symbols)` | The grid as a labelled table, for looking at in a notebook. |
| `to_networkx(matrix, symbols)` | Hands the graph to the `networkx` library, with the sensors named. Self-loops are ignored. |
| `PHYSICS_ADJACENCY_ROWS` | Table 3 of the paper, copied out row by row. The row order matches `PAPER_SENSOR_SYMBOLS` and must not change. |
| `AdjacencyNormalization` | The two allowed values of `method`: `"symmetric"` and `"row"`. |
| `build_random_adjacency(seed, n_edges=None, n_nodes=14, connected=True, sensor_set="paper")` | In `controls.py`. Joins `n_edges` pairs picked at random, by default as many as the set's engineering graph has (Table 3's 41, the common set's 46), every set equally likely; drawn again until every sensor can reach every other, unless `connected=False`. The same seed always gives the same graph. Same pair of return values. |
| `build_rewired_adjacency(seed, adjacency=None, proposals=4000, connected=True, sensor_set="paper")` | In `controls.py`. Rewires `adjacency`, by default the set's engineering graph (Table 3 for the paper's set), by proposing that many swaps, so every sensor keeps its number of connections; carries on for another round of proposals while the sensors are in more than one piece, unless `connected=False`, and gives up after 1,000 rounds. Rejects a matrix that is not symmetric or joins a sensor to itself, and, unless `connected=False`, one that no rewiring could join into one piece: a sensor with no connection, or fewer connections than one less than the number of sensors. Same pair of return values. |
| `swap_ends(first, second)` | In `controls.py`. One swap: connections `(a, b)` and `(c, d)` become `(a, d)` and `(c, b)`, each with its lower position first. It does not check whether the result is allowed; the rewiring does. |
| `graph_generator(seed)` | In `controls.py`. The NumPy random number generator both graphs are drawn from, started from the pair (seed, `GRAPH_DRAW_TAG`), which is (seed, 1). |
| `REWIRING_PROPOSALS` | In `controls.py`. 4,000, the number of swaps a rewiring proposes, measured above. |
| `build_zhou_adjacency(sensor_set="paper")` | In `published.py`. Zhou et al.'s rules applied to one set's sensors, described above: 50 connections for the paper's set, 59 for the usual one, 102 for N-CMAPSS's 18 inputs. Same pair of return values. |
| `build_ren_prior_adjacency(sensor_set="paper")` | In `published.py`. The pairs Ren et al.'s Fig. 2 weights up, as connections: 55 for the paper's set, 61 for the usual one. Same pair of return values. |
| `ZHOU_OPERATING_INPUTS`, `ZHOU_SHAFT_SPEEDS`, `ZHOU_COUPLINGS` | In `published.py`. The six operating inputs of Zhou et al.'s Eq. 3, the four shaft speeds of their Eq. 5, and the rest of their coupling sets in full; each graph uses only the members among its sensors. |
| `ZHOU_PROCESSES` | In `published.py`. The five processes of Zhou et al.'s Table 2 in the table's order: `"operating_condition"`, `"mechanical_transmission"`, `"temperature_evolution"`, `"pressure_evolution"`, `"bleed_air"`. |
| `zhou_process(first, second)` | In `published.py`. The process whose rule joins two variables, named as this project names them (`"Mach"` for their `XM`), or `None` when no rule joins them. Refuses a variable paired with itself. |
| `REN_PRIOR_ROWS` | In `published.py`. Ren et al.'s Fig. 2 for the fifteen sensors either set can hold, one row per sensor, 1 for a dark cell. |
| `EDGE_LABELS` | In `relations.py`. Each of Table 3's 41 connections, written as its two sensors in sensor order, with its step and the source of that label, `"paper"` or `"A-46"`, as listed above. |
| `RELATIONS` | In `relations.py`. The names of the five steps in the paper's order: `"same_station"`, `"speed_correction"`, `"thermodynamic_process"`, `"combustion_control"`, `"cooling"`. A step's label number is its place in this list plus one. |
| `SELF_RELATION`, `NO_RELATION`, `RELATION_TYPES` | In `relations.py`. The label number of a sensor's tie to itself (0), of a pair the graph does not join (-1), and how many kinds a labelled graph layer holds a table of multipliers for (6: the five steps and the tie to itself). |
| `ZHOU_RELATIONS`, `LABELLED_GRAPHS` | In `relations.py`. The names of the five kinds on Zhou et al.'s graph, the same as `ZHOU_PROCESSES`, numbered 1 to 5 in that order; and the two graphs whose connections carry labels, `("physics", "zhou")`. |
| `relation_names(graph="physics")` | In `relations.py`. The names of a labelled graph's five kinds, in the order of their numbers: `RELATIONS` for `"physics"`, `ZHOU_RELATIONS` for `"zhou"`. Refuses any other graph. |
| `relation_table(symbols, graph="physics")` | In `relations.py`. The label number of every pair of the sensors given, in that order, as a square grid of whole numbers. With `"physics"` the paper's labels, refusing a sensor Table 3 has no row for; with `"zhou"` Zhou et al.'s processes, for any sensors. Refuses a sensor named twice. |
| `edge_label_record(symbols, graph="physics")` | In `relations.py`. Every labelled connection among the sensors given, as `[sensor, sensor, kind, source]`, the form a run writes into `summary.json`. The source is `"paper"` or `"A-46"` on the paper's graph and `"A-51"` on Zhou et al.'s. |
| `rgcn_refusal(graph, sensor_set="paper")` | In `relations.py`. The sentence explaining why the labelled graph layers cannot run on that graph or sensor set, or an empty string when they can. |

The graph builders all return the same pair — the grid of numbers, then the
sensor names in row order — so they can be swapped for one another anywhere.
