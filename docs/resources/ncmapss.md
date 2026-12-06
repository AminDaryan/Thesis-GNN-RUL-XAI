# N-CMAPSS dataset (2021)

C-MAPSS records each simulated engine once per flight, at a handful of cruise
conditions, and never says which part of the engine wore out or when. That
makes it a poor answer key for an explanation that claims to point at the
worn part. N-CMAPSS, NASA's second fleet of simulated turbofan engines, was
built to close two of those gaps: it simulates whole flights under flight
conditions recorded on a real airliner, and it ties the start of abnormal wear
to how each engine was flown (Arias Chao et al., 2021, Section 1). It also
stores, beside every reading, the simulated wear of each of the engine's five
rotating modules and a flag that switches when abnormal wear begins (Arias
Chao et al., 2021, Section 2.3 and Tables 7 and 8). Those stored values are
why this project reads it: they say which module the simulation wore, so an
explanation can be checked against them afterwards.

This page explains the dataset from its paper,
Arias Chao et al. (2021), shows where its sensors sit on the engine, sets it
beside C-MAPSS, and says how this project reads it and which of those choices
are its own. The data paper is open access, and its data are released under
CC0 1.0 (Arias Chao et al., 2021, p. 1).

## What the dataset is

N-CMAPSS was made with the same engine model as C-MAPSS, the Commercial
Modular Aero-Propulsion System Simulation (Arias Chao et al., 2021,
Section 2.1). The model is written as one equation (Arias Chao et al., 2021,
Eq. 1):

$$[x_s, x_v] = F(w, \theta) \tag{1}$$

- $w$ are the **flight conditions**, which the paper calls scenario
  descriptors: altitude, Mach number, throttle-resolver angle and the total
  temperature at the fan inlet (Table 4).
- $\theta$ are ten **health parameters**: an efficiency modifier and a flow
  modifier for each of the fan, the low-pressure compressor (LPC), the
  high-pressure compressor (HPC), the high-pressure turbine (HPT) and the
  low-pressure turbine (LPT) (Table 7). The paper calls them unobservable:
  they are settings of the model that make it behave like a worn engine
  (Section 2.1).
- $x_s$ are the 14 **measured sensors** (Table 5) and $x_v$ 14 **virtual
  sensors**, quantities the model computes but a real engine would not
  report (Section 2.1 and Table 6).

Read in words, Eq. 1 says every reading is fixed by how the aircraft is being
flown and by how worn each module is. That is the reason this project gives
the network the flight conditions as well as the sensors, and keeps the health
parameters out of its inputs (assumption A-47).

## Where the sensors are

The drawing below is the engine drawing of the
[C-MAPSS page](cmapss.md#the-engine-and-its-flow-path), with N-CMAPSS's 18
inputs placed on it. Each station is the one its description in Tables 4 and 5
names, such as "total pressure at burner outlet" for P40 (Arias Chao et al.,
2021, Tables 4 and 5). Seven sensors carry the same symbol and the same
description in both datasets, T24, T30, T50, P15, Ps30, Nf and Nc, and keep
the C-MAPSS markers (Arias Chao et al., 2021, Table 5; Saxena et al., 2008,
Table 2). Altitude, Mach number and throttle angle describe the flight, not a
place on the engine, so they stand apart. Where each marker goes is this
project's choice, recorded with the C-MAPSS placements (assumption A-31).

{{figure:engine-ncmapss}}

The dataset paper's own drawing of the engine with its station numbers is its
Figure 2, taken from the model's documentation (Arias Chao et al., 2021,
Section 2.1).

## What one file holds

Each set of data is one HDF5 file (Arias Chao et al., 2021, Section 2.3).
Each file holds a development part and a test part, and each part holds six
kinds of variable: the flight conditions $w$, the measured sensors $x_s$, the
virtual sensors $x_v$, the health parameters $\theta$, the remaining-life
label and four auxiliary columns, which are the engine number, the flight
number, the flight class $F_c$ and the health state $h_s$ (Arias Chao et al.,
2021, Section 2.3 and Tables 3 and 8). The names of the variables are stored
in the file too (Table 3), and this project's reader refuses a file whose
names differ from the paper's.

The remaining-life label is given in flight cycles (Arias Chao et al., 2021,
Section 2.3). One flight cycle is one flight: the paper measures time "in
units of cycles, i.e., flights" (Arias Chao et al., 2021, Section 3.1).

The eight sets differ in which modules wear (Arias Chao et al., 2021,
Table 2):

| Set | Engines | Flight classes | Modules that wear (E efficiency, F flow) | Size |
|---|---|---|---|---|
| DS01 | 10 | 1, 2, 3 | HPT E | 7.6 M |
| DS02 | 9 | 1, 2, 3 | HPT E; LPT E, F (two failure modes) | 6.5 M |
| DS03 | 15 | 1, 2, 3 | HPT E; LPT E, F | 9.8 M |
| DS04 | 10 | 2, 3 | Fan E, F | 10.0 M |
| DS05 | 10 | 1, 2, 3 | HPC E, F | 6.9 M |
| DS06 | 10 | 1, 2, 3 | LPC E, F; HPC E, F | 6.8 M |
| DS07 | 10 | 1, 2, 3 | LPT E, F | 7.2 M |
| DS08 | 54 | 1, 2, 3 | all five, E and F | 35.6 M |

DS08 comes as five files, DS08a to DS08e (Arias Chao et al., 2021,
footnote 1), and the eight sets hold 128 engines in all (Section 2.3). A
flight class is a range of flight lengths: one to three hours, three to five,
and more than five (Arias Chao et al., 2021, Table 1); each engine flies one
class all its life (Section 2.2). DS01, DS04, DS05 and DS07 each wear one
module, a different one each time, which is what a test of whether
explanations move with the worn module needs.

## How the data were made

The paper lists five steps (Arias Chao et al., 2021, Section 3 and Fig. 1):
take real flight conditions recorded on board a commercial jet; impose
degradation on the engine's modules; simulate the whole degraded flight; repeat
with growing degradation until the engine's health index reaches zero; add
sensor noise.

- **Wear has three parts.** Every engine starts with a small random wear, drawn
  uniformly between 0 and 0.01 for each module; it then wears linearly, with a
  slope of −0.001 per flight; and from a moment $t_s$ onward it wears faster,
  following an exponential (Arias Chao et al., 2021, Section 3.1, Eqs. 2
  and 4). The paper's check of the data found "the transition from normal to
  abnormal degradation is smooth" (Section 3.4.2).
- **When abnormal wear begins depends on the flights.** Each module can take
  only so much energy before it starts to wear abnormally, and the energy it
  takes depends on the flights flown (Arias Chao et al., 2021, Section 3.1,
  Eq. 3). In DS02 the longest-flight engine, unit 11, starts at flight 19, the
  shortest-flight one, unit 14, at flight 36 (Section 3.4.3).
- **End of life** is reached when the health index, the smallest of four
  rescaled operating margins, is zero, or after more than 100 flights
  (Arias Chao et al., 2021, Section 3.2, Eq. 5).
- **Noise.** Gaussian noise was added to the measured sensors at a
  signal-to-noise ratio of 65 dB; the flight conditions are real flight data
  and carry their own noise (Arias Chao et al., 2021, Section 3.3).

The health state $h_s$ marks the abnormal part of the wear, not the start of
wear, which runs from the first flight (Arias Chao et al., 2021, Sections 3.1
and 4.2). A label held constant until $h_s$ switches would teach the network
that flag, and an explanation that bends there would report the label; this
project's labels do not use $h_s$ (assumption A-47).

## How this project reads N-CMAPSS

Every choice below is this project's, since no paper re-implemented here used
N-CMAPSS: Wen et al. (2026) report C-MAPSS only (their Table 5), so no
published ESTGNN figure exists for any N-CMAPSS set. Each choice has an entry
in the assumptions log.

- **Inputs** (assumption A-47). The network gets the 14 measured sensors and
  the 4 flight conditions, 18 graph nodes. The health parameters, the health
  state, the flight class, the engine and flight numbers and the virtual
  sensors never reach it. The health parameters and the health state are kept
  in a table of their own, flight by flight, for checking explanations
  afterwards.
- **One row per flight** (assumption A-48). The file holds many rows per flight:
  Table 2 gives DS01, ten engines whose lives end by about 100 flights, a
  size of 7.6 M (Arias Chao et al., 2021, Table 2 and Section 3.2).
  Each flight's rows are averaged into one, so a row is one engine at one
  flight, as in C-MAPSS, and every later step, from the label ceiling to the
  30-flight window, keeps its meaning. The label is the flight's first
  row's; the reader records how far the label varies within a flight.
- **Rescaling** (assumption A-49). The flight conditions vary continuously and
  are inputs, so the rows are not grouped into operating conditions; each
  input is rescaled over all training rows.
- **Scoring** (assumption A-49). The test engines are recorded until they fail,
  as Figure 3 shows for DS02's three test units (Arias Chao et al., 2021,
  Fig. 3), and every row carries its label (Table 3). Every window of a test
  engine is therefore scored, as the paper's own RMSE and score run over all
  test samples (Arias Chao et al., 2021, Eqs. 7 and 8). These numbers cannot
  be set beside C-MAPSS numbers, which score one window per test engine.
- **Sensor graph** (assumption A-47). No source gives a sensor graph for these
  18 inputs. A graph drawn from which module drives which sensor would encode
  the very answer the explanations are to be checked against. Two graphs are
  offered: every input joined to every other, and the 41 most strongly
  correlated pairs of the training engines, as many pairs as the paper's graph
  for C-MAPSS has. The labelled graph layers of assumption A-46 are refused,
  since their labels belong to C-MAPSS's Table 3.
- **Splits.** The file's development engines are the training engines, and the
  test engines stay the test engines. Engines held back for checking progress
  are taken from the development engines, as for C-MAPSS.

Nothing has been trained on a real N-CMAPSS file in this repository yet. The
code was checked on a small made-up file with the documented layout, built
inside the tests and never stored. That check shows the code reads the
layout; it says nothing about the data.

## N-CMAPSS and C-MAPSS side by side

| | C-MAPSS | N-CMAPSS |
|---|---|---|
| Dataset paper | Saxena et al. (2008) | Arias Chao et al. (2021) |
| Engine model | C-MAPSS (Saxena et al., 2008, Section III.A) | the same model (Arias Chao et al., 2021, Section 2.1) |
| Sets | FD001 to FD004 (NASA PCoE, 2008) | DS01 to DS08, DS08 in five files (Arias Chao et al., 2021, Table 2) |
| Time resolution | one snapshot per flight (Saxena et al., 2008, p. 5) | whole flights, climb, cruise and descent (Arias Chao et al., 2021, Section 1) |
| Flight conditions | three operational settings (NASA PCoE, 2008), six cruise snapshots (Arias Chao et al., 2021, Section 1) | four real flight recordings, $w$ (Arias Chao et al., 2021, Section 2.2, Table 4) |
| Sensors | 21 (NASA PCoE, 2008) | 14 measured and 14 virtual (Arias Chao et al., 2021, Tables 5 and 6) |
| Modules that wear | HPC, or HPC and fan (NASA PCoE, 2008) | from one module to all five (Arias Chao et al., 2021, Table 2) |
| Wear stored in the files | no; the files hold engine, cycle, settings and sensors (NASA PCoE, 2008) | yes, ten health parameters for every row (Arias Chao et al., 2021, Table 7) |
| Start of abnormal wear | not recorded, and not tied to past operation (Arias Chao et al., 2021, Section 1) | flag $h_s$ (Table 8), tied to the flights flown (Section 3.1) |
| Test engines | cut off before failure, one true remaining life each (NASA PCoE, 2008) | recorded until failure, a label for every row (Arias Chao et al., 2021, Fig. 3, Table 3) |
| End of life | health index, the smallest margin, reaches 0 (Saxena et al., 2008, Eqs. 7 and 8) | the same kind of index reaches 0, or more than 100 flights (Arias Chao et al., 2021, Section 3.2) |
| Scoring | RMSE and the asymmetric score (Saxena et al., 2008, Eq. 11) | RMSE and the same score, over all test samples (Arias Chao et al., 2021, Eqs. 7 and 8) |
| File format | text files of 26 columns (NASA PCoE, 2008) | one HDF5 file per set (Arias Chao et al., 2021, Section 2.3) |
| Network inputs here | the paper's 14 sensors (Wen et al., 2026, Table 3) | 14 measured sensors and 4 flight conditions (assumption A-47) |
| Sensor graph here | the paper's 41 connections, or a control (Wen et al., 2026, Table 3) | every input joined, or the 41 most correlated pairs (assumption A-47) |

Two rows matter most for this thesis. The wear stored in the files is what an
explanation can be checked against, and nothing like it exists in C-MAPSS.
The scoring row means an N-CMAPSS error and a C-MAPSS error measure different
things and must not be compared as if one were better.

## Getting the files

The files are not in this repository. NASA's Prognostics Center of Excellence
data set repository lists them as entry 17, "Turbofan Engine Degradation
Simulation-2", and the zip is at
<https://phm-datasets.s3.amazonaws.com/NASA/17.+Turbofan+Engine+Degradation+Simulation+Data+Set+2.zip>
(read on 2026-12-05). The paper's own address,
<https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/>,
is where it was published (Arias Chao et al., 2021, Section 2.3). Unpack the
zip and put the file of one set, such as `N-CMAPSS_DS01-005.h5`, into
`data/raw/ncmapss/`; [`data/raw/README.md`](../../data/raw/README.md) says
more. Reading the files needs the `h5py` package:
`pip install -e ".[ncmapss]"`.

## References

- Arias Chao, M., Kulkarni, C., Goebel, K., & Fink, O. (2021). Aircraft engine
  run-to-failure dataset under real flight conditions for prognostics and
  diagnostics. *Data*, *6*(1), 5. https://doi.org/10.3390/data6010005
- NASA Prognostics Center of Excellence. (2008). readme.txt, the description
  of the C-MAPSS data set distributed inside its zip file. NASA Prognostics
  Data Repository. The file itself carries no date.
  [Copy](../references/nasa_2008_cmapss_readme.txt)
- Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). Damage propagation
  modeling for aircraft engine run-to-failure simulation. In *2008
  International Conference on Prognostics and Health Management* (pp. 1–9).
  IEEE. https://doi.org/10.1109/PHM.2008.4711414. The copy is the authors'
  9-page manuscript as NASA distributes it on DASHlink; equation, table,
  figure and page numbers on this page refer to it.
  [Copy](../references/saxena_2008_damage_propagation_modeling.pdf)
- Wen, J.-R., Liang, C.-J., Choy, Y.-S., Fei, C.-W., Li, J., & Keshtegar, B.
  (2026). Explainable spatiotemporal graph neutral network with dynamic SHAP
  enhancement for aeroengine RUL prediction. *Aerospace Science and
  Technology*, *168*, 110875. https://doi.org/10.1016/j.ast.2025.110875
  [Copy](../references/wen_2026_estgnn_dynamic_shap.pdf)
