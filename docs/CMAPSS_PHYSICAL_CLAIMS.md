# Physical claims about the C-MAPSS sensors

Papers that use C-MAPSS explain in physical terms why a sensor matters for the
remaining life and why two sensors belong together in a graph: a sensor sits at
the compressor outlet, two speeds share a shaft, a pressure falls as the
compressor wears. This thesis builds on one such graph (Wen et al., 2026,
Table 3) and asks whether its explanations can be read in the engine's own
terms, so it has to know which of these statements are facts of the dataset and
which are assumptions. Until now they were spread over some thirty papers and
documents. This page gathers every physical claim about the C-MAPSS sensors
found in the works read for this project, with the place in each work, and says
for each how far it can be relied on.

**How to read this page.** Each statement is one of five kinds, and the text
says which:

- a statement of the dataset's own documents (NASA PCoE, 2008; Saxena et al.,
  2008; Frederick et al., 2007), which is a fact of the simulation;
- an output of the engine model at stated conditions (Simon et al., 2008; Simon
  & Rinehart, 2015), which holds for those conditions;
- a claim made by a paper, cited by author and year, which is untested unless
  the text says otherwise;
- a check made outside this repository on the date given and marked "outside
  this repository": it is not a finding and cannot be rerun from here;
- this project's own reasoning, marked "this project's reading".

**Reliability of each paper.** Every paper in the sections below carries one of
five labels: *dataset document*; *engine-model output*; *untested*, for
plausible claims compared with nothing; *untested, with errors*, when at least
one of its claims is contradicted by the dataset's documents or by the data;
and *no physical claim*, for a paper that ranks sensors without a physical
reason.

**Sensor names.** The data files carry numbers, not names. Every name in the
literature, and in this repository's sensor table, comes from reading the rows
of Table 2 of Saxena et al. (2008, p. 3) in order as columns 1 to 21. Columns 11
and 12, called Ps30 and phi in this repository, appear to be the other way
round (see [Columns 11 and 12](#columns-11-and-12)). Where that matters, this
page gives the column number. What a paper says is reported with the paper's
own names.

## At a glance

| Work | What it says about the sensors | Reliability |
|---|---|---|
| [The readme](#the-readme) | Fault modes and conditions of the four subsets | Dataset document |
| [Saxena et al. (2008)](#saxena-et-al-2008) | How the HPC wear was imposed; the sensor list | Dataset document |
| [Frederick et al. (2007)](#frederick-et-al-2007-the-users-guide) | Spools, controller, response to wear | Dataset document |
| [Simon et al. (2008)](#simon-et-al-2008) | Sensor shifts per 1 % fault of each module | Engine-model output |
| [Simon and Rinehart (2015)](#simon-and-rinehart-2015) | Fewer sensors than health parameters | Engine-model output |
| [Wen et al. (2026), ESTGNN](#wen-et-al-2026-estgnn) | Graph rules; why sensors rank first | Untested, with errors |
| [M. Zhou et al. (2025)](#how-the-sensors-are-coupled-claims-by-rule) | Graph rules from an ideal cycle | Untested, with errors |
| [M. Zhou et al. (2027)](#m-zhou-et-al-2027) | Graph rules; learned couplings | Untested, with errors |
| [Cai et al. (2025)](#cai-et-al-2025) | Component links; why sensors gain attention | Untested, with errors |
| [S. Ren et al. (2026)](#how-the-sensors-are-coupled-claims-by-rule) | Couplings taken from M. Zhou et al. | Untested, with errors |
| [Cao et al. (2025)](#sensors-assigned-to-components) | Components, mounting places, one isolated sensor | Untested, with errors |
| [Y. Ren et al. (2026)](#temperatures-and-pressures-along-the-gas-path) | Graph from structure and sensor layout | Untested |
| [Z. Wen et al. (2025)](#fan-speed-and-temperature-together) | Fan speed and nearby temperature | Untested |
| [Y. Wang et al. (2024)](#fan-speed-and-temperature-together) | Fan speed and temperature under wear | Untested |
| [Hong et al. (2020)](#hong-et-al-2020) | Why phi and Ps30 rank first | Untested, with errors |
| [Jin et al. (2025)](#jin-et-al-2025) | Exhaust temperature and fuel use | Untested |
| [Avsar (2026)](#avsar-2026) | Bypass ratio and corrected fan speed | Untested, with errors |
| [Ndao et al. (2026)](#ndao-et-al-2026) | Three sensor clusters; Ps30 first | Untested, with errors |
| [Rezazadeh et al. (2026)](#rezazadeh-et-al-2026) | Thermal stress and combustion signatures | Untested, with errors |
| [Del Prete et al. (2026)](#del-prete-et-al-2026) | Sensors 4 and 13 as turbine anchors | Untested, with errors |
| [Nekkaa et al. (2025)](#nekkaa-et-al-2025) | Falling sensors and lower RUL | Untested, with errors |
| [Özcan (2025)](#özcan-2025) | Thermal, vibration and load effects | Untested, with errors |
| [Andringa et al. (2025)](#andringa-et-al-2025) | Temperature, washing and life | Untested, with errors |
| [Baptista et al. (2022)](#baptista-et-al-2022) | One failure mode; cruise data | Untested, with errors |
| [Dida et al. (2025)](#dida-et-al-2025) | Wear changes efficiency and flow | Untested |
| [Nguyen et al. (2026); Dogga et al. (2025)](#papers-that-rank-sensors-without-a-physical-reason) | Rankings only | No physical claim |

## What the dataset's documents state

### The readme

The readme distributed with the data is the only document that comes with the
files (NASA PCoE, 2008).

- FD001 and FD002 have one fault mode, degradation of the high-pressure
  compressor (HPC); FD003 and FD004 have two, HPC degradation and fan
  degradation. FD001 and FD003 run at one operating condition, FD002 and FD004
  at six (NASA PCoE, 2008, list of subsets).
- Each engine starts with a different, unknown degree of initial wear and
  manufacturing variation, which is normal and not a fault (NASA PCoE, 2008,
  "Experimental Scenario").
- The three operational settings have a substantial effect on engine
  performance (NASA PCoE, 2008, "Experimental Scenario").
- Each engine operates normally at first and develops a fault at some point; in
  the training set the fault grows until the system fails. The data contain
  sensor noise (NASA PCoE, 2008, "Experimental Scenario").
- The columns are the engine, the cycle, three settings and 21 sensor
  measurements, which carry numbers but no names (NASA PCoE, 2008, column
  list).

**Reliability: dataset document.** These are facts of the simulation, with
three limits. The readme gives no label per engine, so in FD003 and FD004 it is
not known which engine carries which fault. In FD003 the engines fall into two
groups of 44 and 56 whose pressures, coolant bleeds and bypass ratio move in
opposite directions, which fits two fault modes but cannot be matched to them
from the documents (outside this repository, 2026-12-05; see
[How each sensor moves over life](#how-each-sensor-moves-over-life)). The
moment at which the fault starts is recorded nowhere in the data. And because
the columns carry no names, every sensor name comes from Saxena et al.'s
Table 2.

### Saxena et al. (2008)

The paper that made the data.

- For the challenge data only the flow and the efficiency of the HPC were
  changed, from initial values to values at the failure threshold; degradation
  of the other modules was left out on purpose (Saxena et al., 2008,
  Section V.C, p. 6).
- The loss follows an exponential law in time from a random initial wear
  (Saxena et al., 2008, Eq. 5, p. 6).
- The scenario is wear from usage, not a particular fault, so one snapshot per
  flight describes the engine (Saxena et al., 2008, Section V, p. 5).
- Maintenance between flights is not modelled; it enters as process noise, so
  flow and efficiency may improve locally (Saxena et al., 2008, Section V, p. 5,
  Fig. 5).
- The model's response surfaces were compared with those of a real engine only
  for their qualitative shape, because that source gave no units (Saxena et al.,
  2008, Section IV.B, p. 3).
- As HPC efficiency and flow are lost, the HPC stall margin falls and the
  exhaust gas temperature T48 rises (Saxena et al., 2008, Figs. 3 and 4,
  pp. 3–4).
- The health index is the lowest normalised operability margin; the limits are
  15 % for the fan, LPC and HPC stall margins and about 2 % for the EGT margin
  (Saxena et al., 2008, Section V.D, p. 6). Eq. 8 on p. 5 names the margins of
  the fan, HPC, HPT and EGT instead.
- Table 2 lists the 21 outputs given to participants as sensors, with names and
  units, phi in pps/psi; T48 and the stall margins were used only for the
  health index (Saxena et al., 2008, Table 2, p. 3).
- The outputs are time series of observables at cruise snapshots (Saxena et al.,
  2008, Section V.C, p. 6).

**Reliability: dataset document.** What it says about how the wear was made is
a fact of the simulation for the challenge data. The public subsets cite this
paper (NASA PCoE, 2008), but FD003 and FD004 add a fan fault that it does not
describe. The response of T48 and the stall margin is an output of the engine
model, and the comparison with a real engine is qualitative. Two statements do
not fit the files: FD001 and FD003 are at sea level, with altitude and Mach
number near zero, T2 = 518.67 °R and P2 = 14.62 psia in every row, not at
cruise (outside this repository, 2026-12-04); and Eq. 8 and Section V.D name
different margins. Table 2 has no index numbers (checked on the page image,
2026-12-05), so the order of its rows is a convention, and the stored phi values
fit pph/psi rather than pps/psi (see [Columns 11 and 12](#columns-11-and-12)).

### Frederick et al. (2007), the user's guide

The guide to the simulator behind the data.

- The engine has two spools, the fan spool and the core spool, whose speeds are
  Nf and Nc (Frederick et al., 2007, nomenclature).
- A fan-speed controller set by the throttle sets the fuel flow; limit
  regulators guard core speed, engine pressure ratio, HPT exit temperature and,
  from below, the static pressure at the HPC exit (Frederick et al., 2007,
  Section 1.1, p. 1).
- Thirteen health parameters represent faults and deterioration: efficiency,
  flow and pressure-ratio modifiers of the fan, LPC and HPC, and efficiency and
  flow modifiers of the HPT and LPT (Frederick et al., 2007, Section 3, p. 21).
- After a sudden fan fault the fan first speeds up, then the controller lowers
  the fuel flow until the fan is back at its demanded speed (Frederick et al.,
  2007, Section 3.1, p. 23, Figs. 3.2 and 3.3).
- When all five modules deteriorate by a 4 % ramp under the fan-speed
  controller alone, fuel flow, phi and T48 rise while the engine pressure ratio,
  thrust and Ps30 fall; the fan speed stays at its demand and the core speed
  falls slightly (Frederick et al., 2007, Section 3.2, p. 24, Fig. 3.5, p. 25).
- With the limit regulators active, deterioration can push a limited variable
  such as T48 to its limit, and its regulator then sets the fuel flow
  (Frederick et al., 2007, Section 3.2, p. 24).
- Table 1.4 gives the fuel flow, speeds, pressure ratio, HPT outlet temperature
  and thrust at 14 flight conditions (Frederick et al., 2007, Table 1.4, p. 5).

**Reliability: dataset document.** The structure, the controller and the
health parameters are facts about the simulator. The responses to wear are
outputs of the model for the runs shown: one flight condition (10,000 ft, Mach
0.25), a fan fault or deterioration of all five modules, and no limit
regulators. They do not describe FD001 as such, where only the HPC wears, at sea
level. Even so, with column 11 read as phi and column 12 as Ps30, FD001 moves as
the deterioration run does: phi rises and Ps30 falls in all 100 engines
(outside this repository, 2026-12-05). The six FD002 conditions are the guide's
FC01 and FC05 to FC09, whose fuel flow, speeds and pressure ratio agree with
Table 1.4 (see [Columns 11 and 12](#columns-11-and-12)). Because the controller
sets the fuel flow, the fuel flow responds to wear in C-MAPSS; it is not an
input.

## What the engine model gives

### Simon et al. (2008)

- A component fault changes its efficiency and its flow capacity together; the
  ratio of the two changes is drawn between 1 and 2 for the fan, LPC and HPC
  and between −0.5 and −1 for the HPT and LPT (Simon et al., 2008, p. 6, Eq. 1,
  Table 1).
- Table 3 gives the shift of eight measured quantities per 1 % fault of each
  module, at 35,000 ft, Mach 0.78, 84 % corrected fan speed, for a 50 %
  deteriorated engine (Simon et al., 2008, Table 3, p. 14). For an HPC fault:
  T30 +5.23 °R, T48 +12.32 °R, fuel flow +0.60 %, T24 +0.27 °R, Ps30 −0.16 %,
  Nc +0.09 %, P24 +0.08 %, P15 +0.02 %. For a fan fault: T48 −3.88 °R, T30
  −1.99 °R, fuel flow −1.02 %, Ps30 −0.81 %, P15 −0.42 %, P24 −0.36 %, T24
  −0.17 °R, Nc −0.08 %. For an HPT fault: T48 +23.47 °R, T30 −3.51 °R, Ps30
  −1.09 %, fuel flow +1.09 %. For an LPT fault: T30 +3.34 °R, Ps30 +0.89 %,
  fuel flow +0.87 %, Nc +0.15 %.
- The example diagnostic method classifies LPC faults correctly in 8 % of cases
  (Simon et al., 2008, Figs. 14 and 15).
- For HPT and LPT faults, flow capacity is reduced while efficiency is
  increased (Simon et al., 2008, p. 6).

**Reliability: engine-model output.** These are the only published numbers
found for how each module's fault moves the C-MAPSS quantities. They come from
a steady-state version of the model at one cruise point, so they give
directions and rough sizes, not FD001 values. With column 12 read as Ps30, the
signs of the HPC row agree with FD001 for every quantity FD001 releases except
P15, whose coefficient is almost zero and which has no clear direction in FD001:
T30 and T24 rise, Nc rises in 71 of 100 engines, Ps30 falls, and phi, the fuel
flow over Ps30, rises (outside this repository, 2026-12-05). The table shows
that faults in different modules reach the same sensors and differ in sign and
size, so it ties a pattern of sensors to a module, not one sensor; and that fan
and LPT faults move the core speed, so the two spools are coupled through the
gas path. The last statement is probably a wording error, since a rise in
efficiency is not a fault; Simon and Rinehart (2015, slide 12) use efficiency
−2 % with flow +1 % for an HPT fault (this project's reading).

### Simon and Rinehart (2015)

- Ten health parameters against six baseline sensors make the estimation
  problem underdetermined (Simon & Rinehart, 2015, slides 3, 9 and 10).
- T25 is the best single sensor to add, for estimation and for fault
  classification alike, with no physical reason given (Simon & Rinehart, 2015,
  slides 11 and 13).
- The results are specific to the model, the noise, the spread of the health
  parameters, the fault set and one linear operating point (Simon & Rinehart,
  2015, slide 14).

**Reliability: engine-model output,** for a linear point model of C-MAPSS40k,
a different engine model from the one behind C-MAPSS. The first point matters
for any explanation of C-MAPSS: with fewer sensors than health parameters, a
pattern in the sensors cannot be traced to one parameter without further
assumptions (this project's reading).

## How the sensors are coupled: claims by rule

The graph papers state their couplings as rules. M. Zhou et al. (2025) and
S. Ren et al. (2026) rank no sensor for the remaining life, so their claims
appear only in this section.

### Sensors at the same station

- Sensors at the same physical location are joined, for example P30 and Ps30 at
  the HPC outlet (Wen et al., 2026, Section 2.3.1, p. 5).
- Adjacent stations are joined, for example T30 with T24, P24 and P30 (M. Zhou
  et al., 2027, Eq. 13).
- Physically adjacent or functionally similar sensors are more likely to be
  joined (Cao et al., 2025, Section II-D.1, p. 4).

Right as physics, and untested. Because Table 3 joins P30 to both the node
called Ps30 and the node called phi, the first rule survives the possible swap
of columns 11 and 12 (this project's reading).

### Physical and corrected speeds

- A physical speed and its corrected value are joined through the standard
  correction, for example NRf from Nf and the inlet temperature (Wen et al.,
  2026, Section 2.3.1).
- Both corrected speeds are corrected with the fan inlet temperature T2:
  NRc = Nc·√(T0/T2) and NRf = Nf·√(T0/T2) (M. Zhou et al., 2027, Eqs. 9 and 10,
  p. 6).

The correction holds exactly for the fan speed: in FD002, where T2 ranges from
445.00 to 518.67 °R, column 13 equals column 8 times √(518.67/T2) within
0.005 % in 99 % of the 53,759 rows (outside this repository, 2026-12-05). The
core speed is corrected with the LPC outlet temperature T24 instead: column 14
equals column 9 times √(518.67/T24) within 0.17 % in 99 % of the rows (same
check). So M. Zhou et al.'s formula is wrong for NRc. The graph of Y. Ren et al.
(2026, Fig. 4) does not join Nc to NRc at all.

### The two spools

- The temperatures correlate through thermodynamic coupling, the pressures
  through the compression, and the four speeds through mechanical coupling by
  shared shafts (Wen et al., 2026, Section 3.2.2, p. 8).
- The fan and core shafts have no fixed connection, so in theory Nf and Nc do
  not influence each other (M. Zhou et al., 2025, p. 4).
- The HPT drives the HPC through the high-pressure rotor and the LPT drives the
  LPC and the fan through the low-pressure rotor, so the four speeds are bridge
  nodes joined to the thermodynamic and mechanical responses (M. Zhou et al.,
  2027, Eq. 5).
- The four speeds reflect mechanically coupled shafts governed by turbine torque
  and compressor resistance (Ndao et al., 2026, Section 4.1).

The guide describes two separate spools (Frederick et al., 2007,
nomenclature), so Wen et al.'s shared shafts are wrong for Nf and Nc. M. Zhou et
al. (2025) are wrong the other way: the spools are coupled through the gas path,
and a fan fault and an LPT fault move the core speed in the engine model (Simon
et al., 2008, Table 3). M. Zhou et al. (2027) describe the two rotors correctly.

### Temperatures and pressures along the gas path

- Thermodynamic links follow the cycle: the temperature chain T24, T30, T50, and
  pressure links between P15, Nf, NRf and BPR (Wen et al., 2026,
  Section 2.3.1).
- The graph is derived from an ideal cycle, with an ideal gas and no losses
  (M. Zhou et al., 2025, Section 2.1, p. 2, and Section 3.1.1, p. 4); the
  authors therefore fuse it with a graph from the data (Section 3.1.2) and name
  ideal conditions and healthy engines as a limit (Section 6).
- Temperatures pass from the fan inlet to the combustor through functions of
  pressure ratio and efficiency, and pressures through pressure ratios and
  recovery factors (M. Zhou et al., 2025, Eqs. 10 to 13); P30 is set mainly by
  pressure fluctuations travelling upstream from the combustor, and Ps30 by the
  compressor's design and speed (M. Zhou et al., 2025, p. 5); T40 is updated
  in time (M. Zhou et al., 2025, Eq. 14).
- Temperatures follow the Brayton cycle, temperature and pressure are linked by
  the isentropic relation, and the outlet pressure of a compressor or turbine is
  the inlet pressure times the pressure ratio times the efficiency (M. Zhou et
  al., 2027, Eqs. 11, 12 and 14); P30 depends on P24, Ps30 on P30 and P15 on BPR
  (M. Zhou et al., 2027, Eq. 15).
- Components are linked mechanically, such as the fan fixed to the main shaft,
  or by the airflow, such as from the LPC to the HPC (Cai et al., 2025,
  Section 3, Figs. 2 and 3).
- The components form the chain fan, LPC, HPC, combustor, HPT, LPT and nozzle,
  with the bypass from the fan (Cao et al., 2025, Fig. 3).
- The way the components are connected gives each a natural mechanical
  property, so the connections of the components and the places of the sensors
  give a graph of the sensors' spatial dependence (Y. Ren et al., 2026,
  Section 3.1, p. 4, Figs. 3 and 4).

The chains are the standard gas path and plausible, but untested. M. Zhou et
al. (2025) call their own physics idealised, while C-MAPSS degradation is
exactly a loss of efficiency and flow (Saxena et al., 2008, Section V.C). Their
P30 and Ps30 statements are not standard compressor physics, since the delivery
pressure follows from the inlet pressure and the pressure ratio, as their own
Eq. 12 says, and their Eq. 14 is a step in time, not a coupling (this project's
reading). In M. Zhou et al. (2027, Eq. 14) the efficiency does not set the
outlet pressure; it sets the temperature rise for a given pressure ratio (this
project's reading). Y. Ren et al. give no rule for any single edge; their core
speed is joined only to the two fan speeds, not to any HPC or HPT sensor nor to
its own corrected value (Y. Ren et al., 2026, Fig. 4).

### Fan speed and temperature together

- Sensor readings interact because of how the sensors are arranged in space: a
  rise in fan speed often goes with a rise in temperature nearby (Z. Wen et al.,
  2025, Section I, p. 1).
- The correlation between a fan speed and a temperature differs between a
  machine in good and in bad condition: the same fan speed may give a higher
  temperature in a degraded machine, for example through increased friction
  (Y. Wang et al., 2024, Section I, p. 2, and Section III-B, p. 3).

Both are general remarks without a source or a test. In C-MAPSS the controller
sets the fan speed from the throttle (Frederick et al., 2007, Section 1.1), so
fan speed and temperatures rise together across flight conditions because both
follow the operating point; within one condition the temperatures rise with
wear while the fan speed is held, changing by +0.006 % over life in FD001
(outside this repository, 2026-12-05). Neither link runs through the sensors
being near each other, and C-MAPSS models wear as a loss of flow and efficiency,
not as friction (Saxena et al., 2008, Section V.C) (this project's reading).

### Fuel flow, phi and the controller

- phi influences T30, P30 and Ps30, and through them htBleed, W31 and W32 (Wen
  et al., 2026, Section 2.3.1).
- Altitude, Mach number, throttle angle and fuel flow are inputs of the
  simulation that directly determine the engine speeds; with Nf, Nc, phi, NRf
  and NRc they are coupled with every other quantity (M. Zhou et al., 2025,
  p. 4). S. Ren et al. (2026, Section 2.1.2, Fig. 2) take these couplings over.
- phi, the ratio of fuel flow to Ps30, is commonly used to judge combustion
  efficiency and engine performance and is directly affected by engine speed
  (M. Zhou et al., 2025, p. 4).
- Altitude, Mach number, throttle, fuel flow, T2 and P2 are external inputs,
  joined to every response but not to each other; phi is fuel flow over Ps30 and
  is joined to Ps30 (M. Zhou et al., 2027, Section 3.1.1, Eqs. 3, 4, 7 and 8,
  pp. 5–6).
- The correlation between exhaust temperature and fuel consumption changes when
  the operating state changes (Jin et al., 2025, Section II-B).

In C-MAPSS the fan-speed controller sets the fuel flow (Frederick et al., 2007,
Section 1.1), so the fuel flow responds to wear and is not an input, and the
data release no fuel flow column at all (Saxena et al., 2008, Table 2). The
guide defines phi as fuel flow per unit of compressor exit pressure, a control
quantity, not a measure of combustion efficiency (Frederick et al., 2007,
Fig. 3.5) (this project's reading). M. Zhou et al.'s (2027) link from phi to
Ps30 holds by definition. Jin et al.'s remark is plausible but cannot apply to
their own example, an FD001 engine, which runs at one operating state
(NASA PCoE, 2008).

### Bleeds and cooling flows

- W31, W32 and htBleed are joined because together they keep the turbine
  section thermally managed (Wen et al., 2026, Section 2.3.1).
- htBleed depends directly on T24 and T30, and W31 and W32 switch their air
  source with P30 (M. Zhou et al., 2025, p. 5).
- htBleed, W31 and W32 depend on the HPC outlet state, T30, P30 and Ps30
  (M. Zhou et al., 2027, Eq. 16).
- W32 measures the LPT coolant leakage and is independent of other factors, so
  it is joined only to T50 (Cao et al., 2025, p. 4).

The first three are plausible and untested. Cao et al.'s claim is contradicted:
W32 is the LPT coolant bleed (Saxena et al., 2008, Table 2), air taken off for
cooling rather than a leakage, and in FD001 it correlates with columns 11 and 12
(|r| 0.77 and 0.76), T50 (0.75), P30 (0.74) and W31 (0.69) (outside this
repository, 2026-12-05), so it is not independent of the other sensors.

### Sensors assigned to components

- Engine health is set mainly by the degradation of the five rotating
  components, whose efficiency and mass flow follow from inlet and outlet
  temperature, pressure and speed; degradation shows as a fall of both; all 21
  sensors are directly or indirectly connected to these states (Cai et al.,
  2025, Section 3, Fig. 4).
- Each sensor belongs to one component: T24 and htBleed to the LPC; T30, P30
  and Ps30 to the HPC; phi to the combustor; W31 to the HPT; T50 and W32 to the
  LPT; Nf and NRf to the fan; BPR to the bypass; Nc and NRc to the nozzle (Cao
  et al., 2025, Table II, p. 7). Because the LPT is connected to the HPT, the
  LPC and the nozzle, T50 is joined to W31, T24, Nc and NRc (Cao et al., 2025,
  p. 4).
- The primary sensors are identified with components (Hong et al., 2020,
  Conclusion 3).

Cai et al.'s description agrees with how C-MAPSS models degradation (Saxena et
al., 2008, Section V.C). Cao et al.'s assignment of Nc and NRc to the nozzle is
wrong: they are the core speed and its corrected value, the speed of the spool
that joins the HPC and the HPT (Frederick et al., 2007, nomenclature). A sensor
measures a station of the gas path, which may lie between two components, not a
component (this project's reading).

### Do the published graphs follow the data?

Several papers assume, or state, that their graphs reflect how the sensors move
together; Cao et al. (2025, Section IV-E, p. 11) write that in FD001 and FD003
their fixed graph largely reflects the correlations between the sensors. In the
FD001 training data, all 100 engines and cycles (outside this repository):

- pairs joined in Table 3 of Wen et al. (2026) have a median absolute
  correlation of 0.68, and pairs not joined 0.69; of the 41 most correlated
  pairs, 18 are Table 3 edges, about as many as chance gives; P15's largest
  correlation with any sensor is 0.16 (2026-12-04);
- the rules of M. Zhou et al. (2027, Table 2) applied to the same 14 sensors
  give 0.66 against 0.70, and share 26 edges with Table 3, 40 % of the edges in
  either (2026-12-04);
- on the usual fourteen sensors, Cao et al.'s graph (2025, Fig. 3, 22 edges)
  gives 0.70 against 0.68, with 7 edges among the 22 most correlated pairs where
  chance gives about 5, and Y. Ren et al.'s graph (2026, Fig. 4, 34 edges) gives
  0.67 against 0.69, with 12 among the 34, as chance gives (2026-12-05; both
  graphs transcribed from the page images).

None of the four graphs follows the correlations of the data more than
slightly. These figures use the repository's column names; the possible swap of
columns 11 and 12 changes one edge of Table 3.

## How the sensors relate to degradation and to the remaining life: claims by paper

### Wen et al. (2026), ESTGNN

- Early in life T50, Nc, Ps30 and phi rank highest; these sensors mainly monitor
  the HPC and the LPT, so early degradation shows in these components (Wen et
  al., 2026, Section 4.4, p. 13).
- The later shift in importance fits a theory of degradation propagation, in
  which component-level degradation spreads to system-level performance; the
  late pattern of Nc, Ps30 and BPR with T50 confirms multi-system degradation
  with coupled thermal, mechanical and aerodynamic subsystems (Wen et al., 2026,
  Section 4.4, pp. 13–14).
- Removing the physics graph raises the RMSE from 11.78 to 12.34 on FD001 (Wen
  et al., 2026, Section 4.3, Table 11).

**Reliability: untested, with errors.** No C-MAPSS subset degrades the LPT
(NASA PCoE, 2008; Saxena et al., 2008, Section V.C), so nothing spreads from
the HPC to other components. T50 rises with the HPC fault alone, in all 100
FD001 engines (outside this repository, 2026-12-05), as the upstream T48 does in
Saxena et al. (2008, Fig. 4). The first claim is also not specific: T30 and P30
sit at the HPC outlet too and rank lower in the paper's Table 12, and its own
Fig. 9 puts Nc, P30, NRf and T24 first. Removing the graph tests whether the
graph lowers the error, not whether any edge is physical. The graph rules are under
[How the sensors are coupled](#how-the-sensors-are-coupled-claims-by-rule).

### M. Zhou et al. (2027)

- A penalty pushes each learned edge weight toward a sign expected from
  physical knowledge or from empirical monotonic relationships (M. Zhou et al.,
  2027, Section 3.1.2, p. 8).
- The speeds and operating inputs act as hubs, consistent with engine physics;
  near failure some couplings are disrupted and become suppressive or
  compensatory; in FD003 the change is widest around the speeds and T30, P30 and
  Ps30 (M. Zhou et al., 2027, Section 5.1, pp. 15–16).

**Reliability: untested, with errors.** The second claim reads the model's
learned weights; it is not a physical test, and the sign penalty builds part of
the agreement in. The paper ranks no sensor for the remaining life. Its errors
in the graph rules are listed under
[Physical and corrected speeds](#physical-and-corrected-speeds) and
[Fuel flow, phi and the controller](#fuel-flow-phi-and-the-controller).

### Cai et al. (2025)

- In FD002, sensors 3, 7, 9 and 14 (T30, P30, Nc, NRc) gain attention because
  they are closely related to the HPC and so the most sensitive to its
  degradation (Cai et al., 2025, Section 4.2, p. 8).
- In FD004, sensors 8, 9, 13 and 14, the fan and core speeds, gain attention,
  which matches the two faults, HPC and fan (Cai et al., 2025, Section 4.2,
  p. 8).

**Reliability: untested, with errors.** The first claim is contradicted by the
data: by how far each sensor moves over life relative to its noise, the four
rank 6th (T30), 10th (P30), 13th (Nc) and 15th (NRc) of 15 in FD002, and
column 11, T50 and BPR move most (outside this repository, 2026-12-05). The
second fits FD004, where the four speeds do move most, but it is not specific to
the fan fault: the fan speeds also move in FD002, which has no fan fault (same
check). Attention weights are not measured contributions.

### Hong et al. (2020)

- phi and Ps30 have the largest effect on the predicted remaining life, which
  suggests that managing the HPC may affect the engine's life (Hong et al.,
  2020, Section 4.3).
- A positive Shapley value marks a component that keeps the engine's life if it
  is well managed; a negative value marks a deteriorating component (Hong et
  al., 2020, Section 4.3).

**Reliability: untested, with errors.** The first claim points at the right
module for FD001 (NASA PCoE, 2008), but fits any HPC sensor, T30, P30, Nc or the
bleeds, equally, so it does not say why phi and Ps30 rank first. The second is
wrong: the sign of a Shapley value says whether the input moves this prediction
above or below the average prediction, not whether a component deteriorates
(this project's reading). The ranking itself is doubtful, because the paper's
Fig. 8 gives non-zero values to T2, P2 and epr, which are constant in FD001.
Both of its top sensors sit at the HPC exit, so a swap of columns 11 and 12
leaves the first claim as it is.

### Jin et al. (2025)

The one physical remark, on exhaust temperature and fuel consumption, is under
[Fuel flow, phi and the controller](#fuel-flow-phi-and-the-controller). The
attention on T50 in its Fig. 12 is given no physical reason.

**Reliability: untested.**

### Avsar (2026)

- A low bypass ratio together with a high sensor 13 (corrected fan speed)
  means a high-stress operating condition of the core (Avsar, 2026,
  Section 3.2.2).
- Sensors 15, 11 and 7 together stand for an underlying physical degradation
  pattern, which is not named (Avsar, 2026, Section 4.2).
- FD002 has multiple fault modes (Avsar, 2026, Section 1.1).

**Reliability: untested, with errors.** As a reason for a short life the first
claim is contradicted: in FD002 the flight condition explains 99.7 % of the
variance of the raw bypass ratio, and within each condition the bypass ratio
rises toward failure in all 260 engines (outside this repository, 2026-12-04
and 2026-12-05), so a low bypass ratio marks a flight regime or a healthy
engine, not wear. The second cannot be checked, since the pattern is not named.
The third is wrong: FD002 has one fault mode (NASA PCoE, 2008).

### Ndao et al. (2026)

- Cluster 1 (T24, T30, T50, P15, Ps30, htBleed) follows the heating and
  pressurisation along the flow path and declines steadily as the core loses
  thermodynamic efficiency (Ndao et al., 2026, Section 4.1).
- Cluster 3 (P30, phi, W31, W32) concerns cooling flows and fuel-air
  regulation, and often increases to compensate for degradation (Ndao et al.,
  2026, Section 4.1).
- Ps30, described as the total pressure at the HPC outlet, is the most
  significant factor in every subset; a higher Ps30 may indicate compressor
  stress, thermal load or compensation (Ndao et al., 2026, Sections 4.3.1 and
  4.3.2).

**Reliability: untested, with errors.** Ps30 is the static pressure and P30 the
total pressure (Saxena et al., 2008, Table 2). The trends of the first two
claims are reversed relative to the paper's own Fig. 5 and to the data: in
FD001, T24, T30, T50 and htBleed rise in all 100 engines, and P30, W31 and W32
fall in all 100 (outside this repository, 2026-12-05). The first place of Ps30
is partly built in, because it is the only representative of the largest
cluster. The paper's claim on the speeds is under
[The two spools](#the-two-spools).

### Rezazadeh et al. (2026)

- Thermal-stress indicators and combustion-efficiency parameters are the
  primary signatures of degradation (Rezazadeh et al., 2026, Section 5.2).
- Sensor 7 is the HPC outlet temperature (Rezazadeh et al., 2026, Section 5.2).
- Three clusters are stages of the one HPC fault (Rezazadeh et al., 2026,
  Section 5.2, Table 4); the abstract and conclusion call them degradation
  modes.

**Reliability: untested, with errors.** Sensor 7 is P30, a pressure (Saxena et
al., 2008, Table 2). The first claim does not fit the fault simulated in FD001,
which is in the HPC, not the combustor (NASA PCoE, 2008), and does not cover the
paper's top sensor, the bypass ratio.

### Del Prete et al. (2026)

- Sensors 4 and 13 are thermodynamic anchors, quantities of the HPT (Del Prete
  et al., 2026, Section 3.2); sensor 13 is a pressure of the LPT (Section 4.6).
- Weighting the training loss by these two anchors makes the model
  physics-aware (Del Prete et al., 2026, Section 3.3, Appendix A.1).

**Reliability: untested, with errors.** Sensor 4 is T50, the LPT outlet
temperature (Saxena et al., 2008, Table 2), and sensor 13 is NRf, the corrected
fan speed, as the data confirm (see
[Physical and corrected speeds](#physical-and-corrected-speeds)). The two
sensors were chosen statistically, as the overlap of two SHAP rankings, and the
paper's own Fig. 2 ranks sensors 11 and 12 higher. The printed loss pushes the
anchors' attribution down, so the second claim does not follow from the method.

### Nekkaa et al. (2025)

- The top sensors correspond to known degradation-related components and agree
  with experts' expectations about engine wear (Nekkaa et al., 2025,
  Sections IV.A and V).
- Decreasing BPR, P30, Nf, NRf, T24 and T30 often led to lower predicted
  remaining life (Nekkaa et al., 2025, Section IV.A).

**Reliability: untested, with errors.** The first claim fits any ranking. The
second contradicts the data for five of the six sensors: in FD001, BPR, Nf,
NRf, T24 and T30 rise in all 100 engines and only P30 falls (outside this
repository, 2026-12-05). The paper's own Fig. 6 shows the data's direction.

### Özcan (2025)

- In FD001, sensors 3, 8 and 21 and the cycle dominate, which reflects thermal,
  vibration and operational load effects (Özcan, 2025, text on Fig. 3).

**Reliability: untested, with errors.** C-MAPSS has no vibration sensor
(Saxena et al., 2008, Table 2), and in all four FD001 panels of the paper's
Fig. 3 sensor 3 is the last sensor while the cycle and the engine number lead.

### Andringa et al. (2025)

- A counterfactual can show that raising a temperature by 1 °F extended the
  useful life by 30 cycles (Andringa et al., 2025, abstract).
- A water wash lowers the engine's temperature and prolongs its life (Andringa
  et al., 2025, Section 5.2).
- A high temperature caused by poor lubrication is only a symptom of the cause,
  so experts should validate the counterfactuals (Andringa et al., 2025,
  Section 5.4).
- Sensor 4 is the total temperature at the LPC outlet (Andringa et al., 2025,
  Table 2).

**Reliability: untested, with errors.** The first claim contradicts the second
and the paper's own Figs. 12 and 13, in which the counterfactuals for a longer
life lower T24. Sensor 4 is T50, at the LPT outlet (Saxena et al., 2008,
Table 2). Washing is plausible for real engines, but C-MAPSS models neither
fouling nor washing; maintenance enters only as process noise (Saxena et al.,
2008, Section V). The caution of the third claim is correct.

### Baptista et al. (2022)

- High prognosability of the SHAP values is expected because FD001 has one
  failure mode (Baptista et al., 2022, p. 16).
- T24, Nf, Nc and NRc have low SHAP prognosability, linked to the low
  trendability of their raw signals (Baptista et al., 2022, p. 17).
- The C-MAPSS measurements are taken at cruise (Baptista et al., 2022,
  Section 4.1).

**Reliability: untested, with errors.** The first claim agrees with the readme
(NASA PCoE, 2008). The second is a statistical link, not a physical one. The
third is wrong: every FD001 row is at sea level, with altitude and Mach number
near zero and T2 = 518.67 °R (outside this repository, 2026-12-04).

### Dida et al. (2025)

- Fatigue, corrosion and scale build-up degrade the rotating components;
  together they change the engine's efficiency and flow capacity, the health
  parameters, which are hard to measure, whereas temperatures, pressures, speeds
  and fuel flow can be measured (Kurz & Brun, 2001, as cited in Dida et al.,
  2025, introduction, p. 1).

**Reliability: untested.** A cited general statement that agrees with how
C-MAPSS models degradation (Saxena et al., 2008, Section V.C). It names no
sensor and gives no reason for any ranking.

### Papers that rank sensors without a physical reason

- For the three test engines closest to failure, Integrated Gradients
  concentrates on sensors 11, 4, 7, 12 and 2; the authors call the plots
  illustrations, not evidence (Nguyen et al., 2026, p. 3).
- SHAP ranks all 18 inputs, the cycle number first, then NRc, Nc, Ps30 and phi
  (Dogga et al., 2025, Section 3.1, Fig. 4).

**Reliability: no physical claim.** Neither paper gives a reason for any rank.
The first input of Dogga et al. is the cycle counter, a clock.

## How each sensor moves over life

This section is a check made outside this repository on 2026-12-05, from the
four training files. For each engine and sensor it takes the mean over the last
10 % of the engine's life minus the mean over its first 20 %, divided by the
standard deviation of all first-20 % readings of the fleet at the same flight
condition. It measures how far a sensor moves relative to its noise, not its
physical size. Column 11 is called phi and column 12 Ps30 here, as the
[next section](#columns-11-and-12) suggests.

- **FD001** (HPC fault, one condition). Rise in all 100 engines: T24, T30, T50,
  phi (column 11), Nf, NRf, BPR and htBleed. Fall in all 100: P30, Ps30
  (column 12), W31 and W32. Mixed: Nc rises in 71 engines, NRc in 57 and P15 in
  59. The largest moves are phi (3.8 standard deviations), T50 (3.7) and Ps30
  (−3.5). In physical units, from the first 20 % to the last 10 % of life: T50
  +22 °R, T30 +13 °R, Nc +35 rpm, Ps30 −1.8 psi, P30 −2.1 psi, phi +1.4 %; the
  fan speed rises by 0.14 rpm (0.006 %), so it is held by the controller
  (Frederick et al., 2007, Section 1.1).
- **FD002** (HPC fault, six conditions). The same directions in all 260 engines
  for every sensor except the speeds, which rise in 154 to 237 engines. By size:
  phi 3.9, T50 3.5, BPR 3.5, htBleed 2.8, T24 2.7, T30 2.6, NRf 2.3, Ps30 −2.3,
  Nf 2.2, P30 −2.1, W31 −1.9, W32 −1.9, Nc 1.9, P15 1.3, NRc 1.1.
- **FD003** (HPC and fan faults, one condition). 56 engines move as in FD001. In
  the other 44, P30, Ps30, W31 and W32 rise instead of falling and BPR falls
  instead of rising; the split is the same 44 engines for all five sensors. The
  readme does not say which engine has which fault (NASA PCoE, 2008).
- **FD004** (HPC and fan faults, six conditions). The four speeds move most (Nc
  5.2, NRc 5.1, Nf 4.2, NRf 4.2), followed by phi, T50 and htBleed; P30, Ps30, W31
  and W32 fall in 148 engines and rise in 101.

## Columns 11 and 12

This section is a check made outside this repository on 2026-12-05. It changes
nothing in the repository: the sensor table still calls column 11 Ps30 and
column 12 phi.

- Table 2 of Saxena et al. (2008, p. 3) lists the outputs without index
  numbers, so reading its rows in order as columns 1 to 21 is a convention. Wen
  et al. (2026, Table 2) and this repository follow it.
- Column 12 is 0.938 to 0.942 times P30 (column 7) at each of the six FD002
  flight conditions. A static pressure at the same station as a total pressure
  must be a little lower than it, and a ratio of 0.94 fits a flow Mach number of
  about 0.3 at the compressor exit (this project's reading). Column 11 is 0.09
  to 0.30 times P30, depending on the condition, which no pressure at that
  station can be.
- Column 11 times column 12, divided by 3600, is the fuel flow in pounds per
  second if column 11 is phi in pounds per hour per psi and column 12 is Ps30 in
  psi. At the six FD002 conditions it gives 6.88, 4.69, 3.89, 1.68, 2.13 and
  1.53, against 6.835, 4.661, 3.863, 1.670, 2.120 and 1.518 in the guide for its
  conditions FC01 and FC05 to FC09, which have the same altitude, Mach number and
  throttle (Frederick et al., 2007, Table 1.4). Fan speed, core speed and engine
  pressure ratio agree too, within 8 rpm and 0.004. The data are about 0.7 %
  higher in fuel flow, as expected when worn cycles are included.
- At FC05 the guide's deterioration run starts at Ps30 of about 372 psi and fuel
  flow over Ps30 of about 45 pph/psi (Frederick et al., 2007, Fig. 3.5); the
  FD002 medians at that condition are 371.5 for column 12 and 45.5 for
  column 11.
- With column 12 as Ps30 and column 11 as phi, FD001 moves as the guide's
  deterioration run does, Ps30 falling and phi rising, and as the HPC row of
  Simon et al. (2008, Table 3) implies. Read the usual way, both directions are
  reversed.

If the columns are swapped, the node this repository calls Ps30 carries phi's
readings, and the node called phi carries Ps30's. In Table 3 of Wen et al.
(2026) the two nodes have the same neighbours except T24, which is joined to
Ps30 only, so the graph changes by one edge; but every explanation that names
Ps30 or phi names the other sensor (this project's reading). No paper read for
this page mentions the question.

## Papers searched without a physical claim, and papers not read

Searched in full on 2026-12-05 for physical statements about the sensors, with
none found beyond the sensor table and general remarks: T. Li et al. (2021), Ma
et al. (2024), L. Wang et al. (2024), Y. Yuan et al. (2025), Q. Zhang et al.
(2025) and Zheng et al. (2026). Yuan et al. (2025) remark that the interactions
between temperatures, pressures and speeds are hard to capture by equations,
which argues for a learned graph rather than for any physical coupling.

Not evaluated: three C-MAPSS papers opened on 2026-10-27, in which no physical
reasoning for sensor importance was noted but whose read depth was not
recorded, Youness and Aalah (2023), Ndao et al. (2025), and one by Kundu and
Hoque whose reference was not recorded.

## References

Works marked "Cited only on this page" are not in
[the reading list](REFERENCES.md); the note under each says how much of it was
read. The others are given exactly as the reading list gives them, and its
entries say what each is used for and where its copy is.

**Andringa, J., Baptista, M. L., & Santos, B. F. (2025).** Counterfactual
explanations for remaining useful life estimation within a Bayesian framework.
*Information Fusion*, *118*, 102972.

> Cited only on this page. Read in full on 2026-12-04, with Figs. 7 to 13 from
> the page images and Tables 1 to 4. The DOI was not recorded.

**Avsar, R. (2026).** Enhancing prognostic model interpretability for advanced
engine failure prediction using prognostic metrics and explainable AI. *The
Aeronautical Journal*, *130*(1347), 1683–1704.
https://doi.org/10.1017/aer.2026.10139

> Cited only on this page. Read in full on 2026-12-04, with Tables 1, 3 and 4
> and Figs. 10 and 11.

**Baptista, M. L., Goebel, K., & Henriques, E. M. P. (2022).** Relation between
prognostics predictor evaluation metrics and local interpretability SHAP
values. *Artificial Intelligence*, *306*, 103667.
https://doi.org/10.1016/j.artint.2022.103667

> Cited only on this page. Read in full on 2026-12-04 in the journal's PDF, with
> Figs. 3 to 6 and Tables 1 to 8.

**Cai, X., Zhang, D., Yu, Y., & Xie, M. (2025).** Knowledge embedded
spatial–temporal graph convolutional networks for remaining useful life
prediction. *Reliability Engineering & System Safety*, *259*, 110928.
https://doi.org/10.1016/j.ress.2025.110928

> Cited only on this page. Read in full on 2026-12-04; Sections 3 and 4.2
> re-read on 2026-12-05.

**Cao, X., Cheng, B., Yang, X., Duan, Y., & Gao, J. (2025).** Remaining useful
life prediction method for turbofan engines based on graph neural networks.
*IEEE Sensors Journal*, *25*(8), 13566–13578.
https://doi.org/10.1109/JSEN.2025.3546498

**Del Prete, A., Mashaallah, Z., & Amato, F. (2026).** From black-box to
physics-aware cognitive agents: A robust XAI framework for predictive
maintenance. In *Proceedings of WOA 2026* (CEUR Workshop Proceedings, Vol.
4307, Paper 36). CEUR-WS.

> Cited only on this page. Read in full on 2026-12-04, with Fig. 2.

**Dida, M., Cheriet, A., & Belhadj, M. (2025).** Remaining useful life
prediction using attention-LSTM neural network of aircraft engines.
*International Journal of Prognostics and Health Management*, *16*(2).
https://doi.org/10.36001/ijphm.2025.v16i2.4274

**Dogga, B., Sathyan, A., & Cohen, K. (2025).** *A model agnostic eXplainable AI
based fuzzy framework for sensor constrained aerospace maintenance
applications* (arXiv:2504.04541v1). arXiv. https://arxiv.org/abs/2504.04541

> Cited only on this page. Read in full on 2026-12-04, with Figs. 1 to 7 and
> Tables 1 to 4.

**Frederick, D. K., DeCastro, J. A., & Litt, J. S. (2007).** *User's guide for
the Commercial Modular Aero-Propulsion System Simulation (C-MAPSS)*
(NASA/TM-2007-215026). NASA Glenn Research Center.
https://ntrs.nasa.gov/citations/20070034949

**Hong, C. W., Lee, C., Lee, K., Ko, M.-S., Kim, D. E., & Hur, K. (2020).**
Remaining useful life prognosis for turbofan engine using explainable deep
neural networks with dimensionality reduction. *Sensors*, *20*(22), 6626.
https://doi.org/10.3390/s20226626

> Cited only on this page. Read in full on 2026-12-04, with Fig. 8 and Tables 2
> and 5.

**Jin, Y., Meng, Z., Hu, Q., & Chen, D. (2025).** Heterogeneous dynamic-aware
GNN for RUL prediction of aeroengine. *IEEE Transactions on Instrumentation and
Measurement*, *74*, Article 3538014. https://doi.org/10.1109/TIM.2025.3569885

**Li, T., Zhao, Z., Sun, C., Yan, R., & Chen, X. (2021).** Hierarchical attention
graph convolutional network to fuse multi-sensor signals for remaining useful
life prediction. *Reliability Engineering & System Safety*, *215*, Article
107878. https://doi.org/10.1016/j.ress.2021.107878

**Ma, M., Wang, Z., & Zhong, Z. (2024).** Transformer encoder enhanced by an
adaptive graph convolutional neural network for prediction of aero-engines'
remaining useful life. *Aerospace*, *11*(4), Article 289.
https://doi.org/10.3390/aerospace11040289

**NASA Prognostics Center of Excellence. (2008).** readme.txt, the description
of the C-MAPSS data set distributed inside its zip file. NASA Prognostics Data
Repository.

**Ndao, M. L., Youness, G., Niang, N., & Saporta, G. (2025).** Improving
predictive maintenance: Evaluating the impact of preprocessing and model
complexity on the effectiveness of eXplainable artificial intelligence methods.
*Engineering Applications of Artificial Intelligence*, *144*, 110144.

> Cited only on this page. Opened on 2026-10-27; how much of it was read was not
> recorded.

**Ndao, M. L., Youness, G., Niang, N., & Saporta, G. (2026).** Explainable
remaining useful life prediction using interpretable divisive feature
clustering. *Applied Stochastic Models in Business and Industry*, *42*(2),
e70084. https://doi.org/10.1002/asmb.70084

> Cited only on this page. Read in full on 2026-12-04, with Table 3 from the
> page image and Figs. 5, 7 and 8.

**Nekkaa, M., Abdouni, M., & Boughaci, D. (2025).** Interpreting NAS-optimized
transformer models for remaining useful life prediction using gradient
explainer. In *Position Papers of the 20th Conference on Computer Science and
Intelligence Systems* (Annals of Computer Science and Information Systems, Vol.
44, pp. 75–80). https://doi.org/10.15439/2025F8176

> Cited only on this page. Read in full on 2026-12-04, with Figs. 4 to 6.

**Nguyen, M. H., et al. (2026).** *Do RUL explanations hold up? Faithfulness and
stability of attributions on C-MAPSS* (arXiv:2610.04278). arXiv.
https://arxiv.org/abs/2610.04278

> Cited only on this page. Read in full on 2026-12-04, with Figs. 1 and 2. The
> full author list was not recorded.

**Özcan, H. (2025).** Interpretable ensemble remaining useful life prediction
enables dynamic maintenance scheduling for aircraft engines. *Scientific
Reports*, *15*, 39795. https://doi.org/10.1038/s41598-025-23473-2

> Cited only on this page. Read in full on 2026-12-04, with Figs. 3 and 4 at
> high resolution and Table 9.

**Ren, S., Han, D., Li, Z., Zheng, C., Zhang, L., & Tang, Q. (2026).** A
knowledge-enhanced spatiotemporal framework for remaining useful life
prediction of aero-engines. *Applied Sciences*, *16*(15), 7419.
https://doi.org/10.3390/app16157419

**Ren, Y., Meng, Z., & Li, J. (2026).** Spatial-temporal graph hybrid neural
network for remaining useful life prediction of aero-engines. *Reliability
Engineering & System Safety*, *274*, Article 112433.
https://doi.org/10.1016/j.ress.2026.112433

**Rezazadeh, N., Lamanna, G., Caputo, F., De Oliveira, M., & De Luca, A.
(2026).** Degradation mode identification and remaining useful life prediction
via an interpretable CNN-BiLSTM framework. *Nondestructive Testing and
Evaluation*. https://doi.org/10.1080/10589759.2026.2660753

> Cited only on this page. Read in full on 2026-12-04, with Figs. 5 and 6 and
> Table 4.

**Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008).** Damage propagation
modeling for aircraft engine run-to-failure simulation. In *2008 International
Conference on Prognostics and Health Management* (pp. 1–9). IEEE.
https://doi.org/10.1109/PHM.2008.4711414

**Simon, D. L., Bird, J., Davison, C., Volponi, A., & Iverson, R. E. (2008).**
*Benchmarking gas path diagnostic methods: A public approach*
(NASA/TM-2008-215271). NASA.

> Cited only on this page. Read in full on 2026-12-04; Table 3 read from the
> page image on 2026-12-05.

**Simon, D. L., & Rinehart, A. W. (2015).** *Sensor selection for aircraft
engine performance estimation and gas path fault diagnostics* (GT2015-43744).
ASME Turbo Expo 2015.

> Cited only on this page. Read on 2026-12-04 in its presentation version (18
> slides, NASA Technical Reports Server 20150019480); the conference paper was
> not read.

**Wang, L., Cao, H., Ye, Z., Xu, H., & Yan, J. (2024).** DVGTformer: A dual-view
graph Transformer to fuse multi-sensor signals for remaining useful life
prediction. *Mechanical Systems and Signal Processing*, *207*, Article 110935.
https://doi.org/10.1016/j.ymssp.2023.110935

**Wang, Y., Wu, M., Li, X., Xie, L., & Chen, Z. (2024).** Multivariate
time-series representation learning via hierarchical correlation pooling
boosted graph neural network. *IEEE Transactions on Artificial Intelligence*,
*5*(1), 321–333. https://doi.org/10.1109/TAI.2023.3241896

**Wen, J.-R., Liang, C.-J., Choy, Y.-S., Fei, C.-W., Li, J., & Keshtegar, B.
(2026).** Explainable spatiotemporal graph neutral network with dynamic SHAP
enhancement for aeroengine RUL prediction. *Aerospace Science and Technology*,
*168*, 110875. https://doi.org/10.1016/j.ast.2025.110875

**Wen, Z., Fang, Y., Wei, P., Liu, F., Chen, Z., & Wu, M. (2025).** Temporal and
heterogeneous graph neural network for remaining useful life prediction. *IEEE
Transactions on Neural Networks and Learning Systems*, *36*(11), 19748–19761.
https://doi.org/10.1109/TNNLS.2025.3592788

**Youness, G., & Aalah, A. (2023).** [Title not recorded]. *Aerospace*, *10*(5),
474.

> Cited only on this page. Opened on 2026-10-27; its title and how much of it
> was read were not recorded.

**Yuan, Y., Yang, Q., Wang, G., Ren, J., Wang, Z., Qiu, F., Li, K., & Liu, H.
(2025).** Combined improved tuna swarm optimization with graph convolutional
neural network for remaining useful life of engine. *Quality and Reliability
Engineering International*, *41*(1), 174–191. https://doi.org/10.1002/qre.3651

**Zhang, Q., Liu, J., Xie, K., & Liu, Q. (2025).** A dynamic spatio-temporal
graph neural network with global and local perception for remaining useful life
prediction. *Expert Systems with Applications*, *282*, Article 127707.
https://doi.org/10.1016/j.eswa.2025.127707

**Zheng, L., Wu, F., Li, C., Estupinan, E., & Qin, Y. (2026).** Dynamic
curvature pooling graph convolutional network to fuse multi-sensor signals for
remaining useful life prediction. *Advanced Engineering Informatics*, *74*,
Article 104693. https://doi.org/10.1016/j.aei.2026.104693

**Zhou, M., Li, Y., Cao, Y., Ma, X., & Xu, Z. (2025).** Physics-informed
spatio-temporal hybrid neural networks for predicting remaining useful life in
aircraft engine. *Reliability Engineering & System Safety*, *256*, 110685.
https://doi.org/10.1016/j.ress.2024.110685

> Cited only on this page. Read in full on 2026-12-04, with the graph of Fig. 4;
> Section 3.1.1 re-read on 2026-12-05.

**Zhou, M., Li, Y., Liu, W., Ma, X., & Xu, Z. (2027).** Uncertainty-coupled
degradation with operating condition matching network for aero-engine
remaining useful life prediction. *Reliability Engineering & System Safety*,
*277*, 113138. https://doi.org/10.1016/j.ress.2026.113138
