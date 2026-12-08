# `playground` — design a run, train it and explain it, from the browser

This folder is the Python half of the playground, the page of the website at
`#/explore/playground` where a run of the network is designed, trained, set
beside the paper and explained. The other half, the part that runs in the
browser and draws the page, is `../assets/playground.js`. When the page needs
something — the choices for its form, the flowchart of one box, a stored run —
it asks the server, and the server answers by calling a function from this
folder; `../server.py` holds the list of those addresses.

Nothing here computes a result. A training run started here is
`scripts/train.py` and an explanation is `scripts/explain.py`; each stores what
it computed in `reports/`, and `runs.py` reads it back.

---

## The files

| File | What it holds |
|------|---------------|
| `settings.py` | Every setting the form offers (`FIELDS`), in the order it draws them, with where each default comes from; the two training procedures, and the variants of the paper's Table 11 written as settings; where each "Read more" leads; and `validate_settings`, which checks what the page sent before anything runs. |
| `commands.py` | The command a checked request becomes (`train_arguments`, `explain_arguments`), and `options()`, everything the page needs to draw its form before anything is chosen. |
| `design.py` | What the Design tab shows before anything runs: the facts about the chosen sub-dataset's files, the cautions (`caveats`), the network those settings build (`preview`), and each box of the pipeline drawn as a flowchart of its own (`stage_detail`). |
| `battery.py` | For an explanation of a battery run: each explained cell's charge curve, its true losses and what ended its life (`cell_truth`), for `cell-view.js` to draw beside the network's values. |
| `runs.py` | The runs and explanations stored in `reports/`, read back for the page, and two runs compared seed by seed. It also checks a request to explain a stored run, since that means finding the run. |
| `jobs.py` | The queue: it runs one command at a time, follows its progress through the file the script writes as it goes, and stops it when asked. |
| `__init__.py` | Nothing of its own. It imports the names the server and the tests use from the files above and offers them under the folder's name, so `playground.validate_settings(...)` works without saying which file it is in. |

The table is in the order the files depend on one another: each one imports
only from files above it.

```
settings.py   imports from none of the others
commands.py   imports from settings.py
design.py     imports from settings.py and commands.py
battery.py    imports from none of the others
runs.py       imports from settings.py, design.py and battery.py
jobs.py       imports from settings.py, commands.py and runs.py
```

That order is what lets Python load them at all. If two files each imported a
name from the other, whichever was loaded first would stop half-way to load
the second, and the second would then ask for a name the first had not reached
yet: Python's error is "cannot import name … from partially initialized
module".

**Why five files.** Until 2026-10-02 all of this was one file,
`playground.py`, of 2,713 lines, and it was split along the five jobs it did.
The split was worth making because those jobs are only loosely tied: counted
over every top-level name, 144 uses of one stay inside its file and 33 cross to
another, and 26 of those 33 are uses of `settings.py`. A few names were placed
by what they use rather than where they stood: `caveats` sits in `design.py`
because it reads the data files' facts, `validate_explain` in `runs.py` because
it looks for the stored run, and the page's names for the temporal stages and
the explanation methods in `settings.py`, which every other file may read.
Nothing else changed: every statement and every comment of the old file is in
exactly one of the new ones, checked by comparing the two programs' syntax
trees statement by statement.

---

## The playground: design, explain, history

The page at `#/explore/playground` is where the parts of the method can be
swapped and the effect seen. Its three main tabs have icons beside their
names: sliders for Design a run, a magnifying glass for Explain predictions,
and a clock with a backward arrow for Run history. They are sections that can
be revisited independently, so they carry no step numbers:

1. **Design a run.** Choose the dataset (C-MAPSS or N-CMAPSS) and its
   sub-dataset (FD001 to FD004 of C-MAPSS, DS01 to DS08e of N-CMAPSS), the
   preprocessing, the
   temporal stage (the part that turns each sensor's window of recent cycles
   into the few numbers per sensor the graph layers receive; the paper's is an
   LSTM, a kind of recurrent network, one for each sensor), the sensor graph
   and the widths of the graph layers (GCN, for graph convolutional network,
   the layers in which each sensor's numbers are mixed with its neighbours'
   in the graph), and the training settings. The graph layers are the three of
   the paper's Table 4, and can be left out altogether (the paper's "w/o GCN"
   model, below); otherwise only their sizes change.
2. **Explain predictions.** Select a stored trained run, apply an explanation
   method, and explore its output. The run can be changed here directly.
3. **Run history.** Everything that has been run, under two tabs of its own:
   the training runs and the explanations, each with the jobs that have not
   finished among them. A run opens with its four measures beside the
   paper's, every seed's curve and predictions, and any two runs can be
   paired seed by seed. The badge counts jobs running or waiting.

The design form shows one of six tabs at a time: Data, Preprocessing,
Temporal stage, Graph layers, Training config, and Train model. Training
config contains the procedure, passes, learning rate, repeats and device.
Train model holds no setting: it shows the run summary and the Train button,
described further down.
The **pipeline** draws the data, preprocessing, temporal stage, graph layers,
and the remaining life that comes out. Its numbers still match the inner
design tabs. A browser that remembered the former Repeats tab opens Training
config.

The data are what goes into the pipeline, not one of its steps, so the
pipeline draws them the way it draws the remaining life that comes out: a
picture and words, "FD001", above the first arrow, rather than a numbered box.
They still open their own flowchart, and their tab carries their picture where
the others carry a number. The steps are then numbered from 1, Preprocessing.
The author asked for this on 2026-09-26.

**The dataset comes first (since 2026-12-05, at the author's request).** Two
choices, C-MAPSS (2008) and N-CMAPSS (2021). The sub-dataset table below it
then lists only that dataset's sub-datasets, with the columns its own paper
gives (for N-CMAPSS: engines, flight classes, failure modes, degraded modules
and size, from Table 2 of Arias Chao et al., 2021), and the sensor graph and
sensor scaling lists offer only what the dataset can take
(`data/datasets/README.md`). Switching the dataset moves any setting the new
dataset does not offer to its first choice. The pipeline on the
right then names the data box after the dataset ("N-CMAPSS DS01"), and every
flowchart follows: the data box shows the file averaged per flight and the
answer key set aside (assumptions A-47 and A-48), preprocessing rescales as one
condition (A-49), and the temporal stage and graph layers draw 18 sensors.
The dataset is not saved with a run: its sub-dataset names it.

The sensor graph list offers, besides the paper's graph and the two
comparisons, "Zhou et al.'s physics rules" (since 2026-12-06, after the author
asked where the physical graph was for N-CMAPSS): the graph another study
draws from engine physics, by the same rules for both datasets, so it is the
one physical graph N-CMAPSS can take (assumptions A-45 and A-50). On C-MAPSS
it stands beside the paper's own graph as another reading of the same physics.
The explanation form's sentence on Shapley values counts the sensor
combinations of the run's own dataset: 16 384 for C-MAPSS's 14 sensors,
262 144 for N-CMAPSS's 18 inputs (until 2026-12-06 it said 16 384 for both).

The sub-dataset is chosen from a table (since 2026-11-16, at the author's
request). Its four rows are FD001 to FD004, and its four columns are the
counts transcribed from the paper's Table 5: training engines, test engines,
operating conditions and fault modes. All four sub-datasets can therefore be
compared before one is chosen. Until then four buttons chose the sub-dataset,
and the counts of the chosen one alone stood in a strip under them, so
comparing two meant choosing each in turn. A row of the table is the choice.
Each row holds a radio button, the kind of button of which only one in its
group can be on, and every cell of the row is a label of that button, so a
click anywhere in the row chooses it. The chosen row is tinted, and the arrow
keys move the choice from row to row, as in any group of radio buttons. A row
is 44 pixels high.

Below the table, the Data tab describes the selected data instead of leaving
the rest of the tab empty. The files are measured from the three real files in
`data/raw/`: their row and column counts, engine counts and the shortest and
the longest history, "128–362 cycles" for FD001's training engines. The middle
length stood between the two until 2026-11-16, when the author had it taken
out as redundant, together with the words "Used together" beside the two test
files. The table of engine sensors then lists all 21 sensors. A row starts
with the sensor's symbol, gives its file column, measurement, unit and
location, and ends with whether the paper uses it. Under it, the row section explains the 26-column structure and
shows ten consecutive rows measured from the selected training file: engine,
cycle, all three operating settings and the first three sensor inputs. Changing
FD001–FD004 updates the facts and sample in place. When the files are not
present, the page keeps the published counts and shared column description but
says plainly which measurements it cannot make.

Each box of the pipeline shows its step's number in its top left corner, a
small picture of its step, and what the step is now, "LSTM" or "GCN", so a
step's name is said once, on its tab, and the number ties the two together.
The preprocessing box is the exception: its step has no one value to show, so
it carries its step's name, and a screen reader hears that name once. The
pictures are a store of records for the data, sliders for the preprocessing,
whose steps adjust the readings, a memory cell with a return arrow for the
temporal stage, and three joined circles for the graph
layers; an hourglass stands above "Remaining life". A funnel stood for the
preprocessing at first, and was changed because it reads as "filter", while
the preprocessing removes nothing. The step being worked on is marked by its
filled number alone. The same picture heads the step's own flowchart. The
pictures are drawn in the page itself, not fetched, and say nothing a screen
reader needs, so it skips them.

All six design tabs, including Train model, fill the same available height
between the navigation and the bottom of the page. Their contents scroll
between the fixed tab strip and Reset all, so opening Train model, which
holds the layer table, does not resize the surrounding boxes. Hidden panels take
no space. On a narrow screen the diagram takes two fifths of the available
height and the settings take three fifths; both scroll independently. Very
short screens retain a minimum page height so both areas remain usable.

When the inner design tab names do not fit in one row, only the chosen tab
keeps its name on screen and the others show their numbers. Each remains
named for a screen reader and when the pointer rests on it. If that row also
does not fit, all names are visually hidden. The chosen step is remembered
in the reader's browser. The main tabs always keep both their icons and text;
their text wraps on a narrow screen. With the menu open, the six names fit
in one row in a window at least 1514 pixels wide; the five names before the
Train model tab fitted from 1396. Both were measured on 2026-11-16 in
Chromium on Linux, where the page's text is set in Inter. On Windows the
page uses Segoe UI, whose letters have other widths and were not measured,
so both figures differ there.

A tab carries a small dot on its number while any of its step's settings
differs from its default. The chosen tab does not, because there every such
setting shows its own way back, an arrow beside its name. Reset all stands at the foot of the settings card,
under whichever step is shown; with no heading above the card, it starts level
with the pipeline's card beside it.

Where the Design tab's own area, the page to the right of the menu less its
margins, is at least 880 pixels wide, the pipeline stands top to bottom in a
column to the right of the form, and stays where it is while the page scrolls,
so the map is always in view. The form takes up to 960 pixels and the column
everything to its right, never less than 400: at a window 1920 pixels wide with
the menu closed, and no scroll bar taking room, the column is 841 pixels wide. The author asked for the column
to fill the page's width, where it had stopped at 480 and left a band of
nothing at the right. Inside it, the boxes keep the widths they have in a
narrow column, 320 pixels for a box of the overview and 480 for a step of a
flowchart, and stand in its middle.

The diagram and settings columns share the available page height. Their
headings stay in place while the content below scrolls. At a 1440 by 900
viewport with the navigation open, both measured 735.2 pixels tall on
2026-09-27, ending 16 pixels above the bottom of the viewport. The height
remained the same across all five design tabs. The overview's boxes stand
in the middle of the diagram column. At
880 the form beside the column keeps 456 pixels, room for two cells of its
grid (next section): the card needs 418 for them, 384 for the two cells and
the space between them, plus its padding and border. On a narrower
area there is no room for both, and the pipeline stands above the form instead,
left to right when its boxes fit. With the menu open, the area reaches 880 in a
window 1232 pixels wide plus the width of the browser's scroll bar.

Choosing a box opens that step's own flowchart in the pipeline's place, and
opens the same step's tab in the form, so beside the form the settings are
next to the drawing of what they decide; above the form, on a narrower area,
the tab is further down the page, and each value in the flowchart leads to its
setting. "Pipeline" (or Escape) leads back; the section after next says what
each flowchart shows.

The sensor graph is built while the data is prepared, but its setting sits in
the Graph layers step, beside the layers that use it, because that is where
the pipeline draws it: as the first step of the graph layers' own flowchart,
not as a label on their box.

The chosen design step's number is filled in on its tab and on its pipeline
box. The main navigation uses icons, so its sections are visually distinct
from these numbered steps.

The last tab, Train model, holds the Run summary and nothing else. Its card
has the same background, rounded corners, padding, and icon heading as the
settings cards of the other tabs. It names
the selected data, temporal stage, graph and window length, followed by the
built network's size and its layer table. These describe the whole
configuration, the settings of all five tabs before it. Anything that stops
or qualifies training stands directly above the Train button. Changing the
number of repeats, on the Training config tab, updates that button and the
relevant cautions.

The tab is not a step of the run. The pipeline has no box for it, and the
tab never carries the dot that says a setting was changed, since it has
none. The list of steps the server sends
(`GROUPS` in `settings.py`) therefore does not hold it; `playground.js` adds
it after them (`TRAIN` and `formTabs`).

Until 2026-11-16 the Run summary stood at the end of Training config, under
its five groups of settings, and the author asked for a tab of its own. With
the default settings and the NASA files absent, so that one caution stands
above the button, the whole button came into view after 881 pixels of
scrolling in a window of 1440 by 900 pixels and after 1031 at 1366 by 768.
On its own tab it is in view at once at 1440 by 900 and after 37 pixels at
1366 by 768, where the card is 538 pixels tall and the panel 501. Measured
in Chromium on 2026-11-16, before and after the change.

The Procedure section is visible even though its controls are provided by
the procedure renderer rather than its ordinary field list. An empty field
list alone must not hide that section.

### How a setting is drawn

Each setting's name stands directly above its control, followed by its i
(the small circled i beside a name, which opens a card saying what the setting
is for and where its default comes from; the section "Where each default comes
from", further down this part, describes it), and the settings of a step stand
side by side in a grid of cells: one across in a card less than 416 pixels
wide inside its border, two across from there, and three from 834, where each
cell is at least 256 pixels. Measured on 2026-09-26, in windows 1440 and 1920 pixels wide with
the menu open or closed, one name takes two lines, "Same held-back engines for
every seed", which wraps beside its switch; in a window 1024 wide with the menu
closed or 1280 with it open, where two cells of 228 and 220 pixels stand
across, five do. The first version put the name at the left of a row and
the control in the row's right half, so the eye crossed the page from one to
the other. Measured at a window 1440 pixels wide, from the end of each
setting's name to the start of its control, that crossing was 252 pixels for
the middle one of the 28 settings on show and 355 at the most; with the name
above, the middle one is 6 pixels. Rows of cells also take less height than a
row for every setting: with every group open one under another, the groups took
2814 pixels, and 1995 once their settings stood in cells, before the groups
became tabs.

The cells of one row share their two lines, the names' and the controls': a
name that needs two lines pushes its neighbours' controls down with its own,
so the controls of a row always stand on one line and every name sits on the
line just above its control. A name that wraps keeps its i on the line of its
last word. The browser will break a line where a name's element ends and the
i begins, whatever character stands between the two, so each name is drawn in
two parts, all but its last word and then its last word held on one line with
the i; both parts name the control, and Chrome's accessibility tree reads
"Passes over the training data" as the name of that field, not the first part
alone.

A switch is the one control whose name stands beside it, to its right, on the
line of the other controls, as a switch's name does in every other program;
a click on the name turns it, and a name too long for the room beside the
switch wraps there. Above the switch, its name stood alone on the names' line
over a control two thirds of a field's height. A number with a unit shows the
unit inside the field's box, "30 cycles", and every number field but the three
graph layer widths is the same width, 128 pixels, so the fields of a step line
up; before, the unit floated beside a field 96 pixels wide.

**The settings of a pipeline box follow its flowchart.** In the tabs of the
preprocessing, the temporal stage and the graph layers, the settings stand in
groups named after the steps of the box's own flowchart that they decide, in
the order those steps run, each group under the same small picture the step
has in the flowchart: Preprocessing reads "Cap the labels", with the label
ceiling and whether the test labels are capped, then "Smooth each sensor",
with its weight, then "Rescale each sensor" and "Cut into windows". A group
that holds a single list of options names it, so the list has no name of its
own and its i stands beside the group's name; a step that can be switched off,
the smoothing, has its switch in its group's top right corner. Switched off,
the group stays in view, faded, with its settings out of use, so the reader
sees what switching it back on would bring, and the step leaves the box's
flowchart, since it no longer happens. A group whose settings
are all hidden, the recurrent network's size when the stage is not recurrent,
is hidden with them, and a group's name that depends on the settings, "One GRU
per sensor", follows them. `SECTIONS` in `playground.js` holds the groups; the
author asked for them on 2026-09-26. The Data and Training tabs have
no flowchart to follow and are grouped by subject the same way: the
sub-dataset; and the procedure, passes, learning rate, repeats and device. Each group stands on a panel of its own, in the panel grey, so it
is seen as one thing and told from the next, as the author asked; the panels
stand 12 pixels apart.

A list of options, such as the sensor scaling, takes a whole row and stands as
many options across as the settings above it stand, one, two or three, so the
radio buttons fall on the settings' columns: each option is as wide as a
column and the 16 pixels between two, 8 of them on either side. The words of an
option are its value, so they are set in the regular weight, and the setting's
name above them in the heavier one. The radio button is the control, so an
option has no frame of its own: the chosen one is filled with a tint of the
accent colour and the one under the pointer with a pale grey. With a frame
round every option, the Training step alone drew seven frames. The list reaches
8 pixels past its cell on each side, so its radio buttons stand in line with
the names and fields above them.

The one list of more than four options that shares a single source, how the
learning rate moves from its first value to its last, is a menu instead, in
the row of the two rates it joins; it took three rows of options on a row of
its own, and made Training the tallest step and every step that tall. A list
whose options come from different places keeps its options in view, each with
its own i. The graph layer widths share one cell, each of their three fields a
third of it up to 72 pixels. The sub-dataset takes a row of its own, a table of
its four choices under its name (see "The playground" above). Inside a step, the
lists about what the step is for come first: the temporal stage, the sensor graph and its rescaling. The
small settings follow, and a list about something else, the sensor scaling,
follows them on a row of its own; `FIELDS` in `settings.py` holds that order.

A setting that differs from its default shows a symbol straight after its
name: an arrow turning back, which puts that one setting back. Where one
setting names a whole group, by its switch or as the group's one list, the
symbol follows the group's name and its i instead; the training procedure's
follows "Procedure". Resting the pointer on it says what the default is,
"Back to default: 125" for the label ceiling, and a screen reader hears the
setting's name and its default. The symbol is a button 32 pixels across around
a drawing of 16, the size of the i beside it. Its place is kept, empty, while
the setting is at its default, so it comes and goes without the form being
drawn again, and no control moves when it does. Until 2026-11-16 a button
with the word Reset did this, and stood beside a small setting's control,
beside a list's name or under a list, a different place for each kind of
setting; the author asked for one symbol next to each name in its place.
Choosing it leaves the keyboard's focus on the setting's control, and Reset
all leaves it on Reset all. Three
settings have no symbol of their own, the dataset, the sub-dataset and the graph
layers in the network: each is a short list whose first option is the default, so the
default is one click away, and Reset all still returns both (the graph layers'
own Reset was removed on 2026-11-14 at the author's request). The
inputs only the chosen procedure shows stand directly under its options, on
the same columns as every other setting. They were once indented, with a line
down their left edge, which set them under the first option, the one they do
not belong to.

The Explain predictions tab's form is drawn the same way, by the same function.

A number field's value is reported when the field loses the focus, which a
press of the mouse elsewhere causes. What depends on the settings is therefore
changed in place, never drawn again, unless what it shows has changed: a click
on a pipeline box, a flowchart's value or a Reset, made straight after typing a
number, would otherwise land on a button that had just been replaced, and be
lost. For the same reason a step's open flowchart only turns grey when the
settings move, and its steps are replaced when the new answer arrives.

Each number field's default lies on the steps its arrow keys take, counted
from its lowest allowed value; a test checks it. The browser marks any other
value invalid, and three fields once held their defaults between two steps,
so their arrow keys could never land on the paper's values again. Their lowest
allowed values were moved onto the steps: a first learning rate of at least
0.0001, a last one of at least 0.00001, and a smoothing weight of at least 0.05.

A switch turns wherever it is clicked. Its drawn track lies over the
checkbox, which is invisible, and lets the click through to it; before, only a
switch inside a label turned, since the label passed the click on, and the
switches of the Design tab, which sit beside their names rather than inside
them, could not be turned by a click at all.

The page tells the browser which of its two colour schemes is showing, so the
browser's own parts of a control, a radio button's circle and a number field's
arrows, are drawn to match. Before, the dark page left them light, and an
empty radio button read as a chosen one. A switch or a row of choices shows a
solid ring in the accent colour when the keyboard reaches it, as every other
control does, since the pale glow used before measured 1.5 to 1 against the
page.

### A box's own flowchart

A box of the pipeline stands for several steps of the code, and its flowchart
shows them, top to bottom, in the order the code runs them. Each step is a box
of centred words: its name, the values that decide it and how many numbers it
learns; what it does, in a sentence or two, and, under a thin line, where it
comes from are behind its i. Until 2026-11-16 most steps also carried a line
of their own under the name, such as "Use the training engines to set each
sensor's scale." Each said in fewer words what the card behind the i already
says, and the author had them all taken out, so a step is now its picture,
its name and its values. Each value a setting decides is a link to that
setting, so a step decided by two settings, such as the window's length and its
spacing, carries two links.

Each step shows a small drawing of what it does above its name, so it can be
recognised and remembered by its shape as well as its words: a jagged line
made smooth for the smoothing, a window over a line of cycles for the cutting
into windows, a few sensors joined by lines for the sensor graph, a table for
its rescaling, arrows from connected sensors into a filled sensor for a graph
layer, an S-shaped curve for **Predicted life fraction**. That step produces
one fraction of the life ceiling per window; **Scale to cycles** converts it
to remaining flight cycles. Its information card explains that `(B,)` holds
B values in one dimension and that B counts the windows processed together. The last layer initially gives `(B, 1)`;
`squeeze(-1)` removes the one-value axis without removing any predictions.
The server names each step's drawing (its `picture`),
and the groups of the form that decide a step carry the same drawing. The
words that open and close a flowchart, what comes in and what goes out, stand
with the picture of the box they come from or go to, as the overview draws
its input and output.

The sensor graph is not a step the windows pass through: it is a second input
of the first graph layer. So the graph layers' flowchart draws it as a branch
beside the main line: the arrow from the temporal stage carries `(B, 14, 1)`
straight down to graph layer 1, and beside it the sensor graph and its
rescaling end in their own arrow, `(14, 14)`, into the same layer; each of
the two writes its shape once, on the arrow under it. Drawn in a
single line, as it first was, the arrow into "Sensor graph" said the windows
went into the graph.

With the LSTM or GRU stage, the step that runs the networks shows one button
per sensor, fourteen in all, as the paper's Section 2.2 gives each sensor a
network of its own; one button when a single network is shared. A button
opens that network from inside in the pipeline's place, and the way back leads
to the stage's flowchart: a drawing of the network as it is usually drawn,
with the memory along the top for an LSTM, the gates fed by the cycle's
reading and the hidden state, and the new hidden state it hands on, then each
gate in words with its learned numbers, read from the built network, and how
many times the network runs, once per cycle of the window. The fourteen
networks have the same parts and learned numbers of their own. The author
asked for the drill-down on 2026-09-26.

Every arrow carries what passes along it. **Preprocessing names the quantities
in words:** rows, columns, sensors and cycles. A row means one engine at one
flight cycle. Boxes name the operation and its selected setting; the arrows
carry the sizes. The selected sensors become model inputs when windows are
made; the identifiers and answers remain in the working table. The separate
test file is named at the entrance and stays separate for scoring.

**Correction, 2026-09-27:** the earlier arrows repeated `(20 631, 27)` with no
explanation of either number. The author could not tell what the first meant.
The counts were correct, but the diagram assumed the knowledge it needed to
teach. An initial replacement put real-row calculations in every box. That
made the flow hard to follow, so on 2026-09-28 the examples were moved out of
the diagram. The calculation details belong on **Follow one real example**.
The engine split and final window groups still show their counts with their
purpose. The exit defines `B` as the number of windows processed together
and names the chosen maximum batch size.

For FD001's default settings and seed 42, engine 1 at cycle 2 starts with
sensor T24 at 642.15 and 190 cycles left. Capping changes the answer to 125;
smoothing changes the reading to `0.5 × 642.15 + 0.5 × 641.82 = 641.985`,
using the first cycle's reading, 641.82. Rescaling gives −1.6039, displayed
rounded to four decimal places. These are different changes to different
columns. Its first windows span cycles 1–30, 2–31 and 3–32, with the remaining
life at each final cycle as their answer. The actual window endpoints and
targets returned by the pipeline remain available in its response
for checks; changing the length or spacing changes those examples. The worked
example can be checked with:

```bash
python -m pytest tests/test_examples.py -k preprocessing -v
```

The file rows, split counts, changed readings and window ranges are read or
computed afresh for the selected settings, never supplied as invented sample
data. Missing files leave the examples absent. The diagrams use concise labels;
the full examples are kept for the dedicated explanation page and checks.
The Data flowchart shows training and test readings. The test-answer file
remains in the file details table, where its use in checking predictions is
explained, rather than adding an evaluation branch to the preparation flow.

The shape of what a step hands on, the size of the table of numbers passed to
the next step, is written on the arrow under the step, and so reads as the next
step's input: each step is seen as what comes in above it, what is done to it
and what goes out below it. In the graph layers' flowchart, for one, the
arrow into "Rescale the graph" carries `(14, 14)`, the table of which sensors
are joined, and the arrow out of it carries the same shape rescaled. Each shape
is written once: the words that open a flowchart put theirs on the arrow under
them, and the words that close it show their own only when it differs from the
one on the arrow above them. Preprocessing also names the quantities at its
entrance, and the card behind the i of its last arrow explains `B`.
Steps that work side by side on the same input, such as the three files of a
sub-dataset, share one row, and each shows its own shape inside its box, since
no one arrow could carry three. In a shape, `B` is the number of windows the
network is handed at a time. Before, the shape stood at the right edge of each
step's box, in a column of its own, beside the step's name, where it read as a
property of the step rather than as the thing passed from one step to the next.

| Box | Its steps |
|---|---|
| 1 Data | the training engines, the test engines and the file of their remaining life, side by side; a remaining life for every row; and the 14 of 21 sensors kept, in Table 3's order |
| 2 Preprocessing | capping the labels, smoothing, holding engines back, finding the operating conditions, rescaling and cutting windows; the groups appear immediately after holding engines back and persist through the remaining steps |
| 3 Temporal stage | for the LSTM or the GRU: splitting the window by sensor, one network per sensor (or one shared by all), its last hidden state, and the one weighted sum, shared by all sensors, that turns it into the numbers the graph layers receive; for the other stages, what each does to a window instead |
| 4 Graph layers | the sensor graph, its rescaling, the three graph layers, the flattening, the fully connected layer, the output and its scaling to cycles; with the graph layers left out, only the flattening of the temporal stage's numbers and the steps after it; with labelled connections, a step that labels the connections after the rescaling, and the three layers as labelled graph layers |

**A tag never claims a value the paper did not print.** Where a step is an
operation the paper describes, its tag names that part of the paper whatever
the value: capping the labels is the paper's Eq. 19 at any ceiling, and the
ceiling of 125, read off the paper's Fig. 7, is this project's choice
(assumption A-01), said in words. Where a step is itself one setting's value,
such as the window length, the share of engines held back or the kind of
rescaling, it carries that setting's tag only while the value is the default.
Any value that is not the default is said to be so in words, naming the setting
and where its default came from; for a window of 40 cycles the step reads that
the window length "was changed from its default, 30 cycles (the paper's Table
6)", and carries no tag. This rule came from a review that found the first
version tagging a changed window with Table 6, and a shared LSTM with the
Section 2.2 it departs from.

**Choosing a procedure and applying its split happen in different places.**
Training owns the procedure control because validation also decides which
saved model to keep. Preprocessing applies its engine split before fitting
the rescaling statistics. Each arrow keeps its compact summary of the training
file, with an **i** beside it for the full breakdown. That card shows training,
validation and test row counts immediately after **Hold engines back**, carries
those groups through rescaling, and shows their window counts after **Cut into
windows**. It opens on hover, keyboard focus or click. The diagram has no
additional two-set or three-set operation. The stored
windows are collected by engine later in the pipeline, using the same
membership chosen earlier. This is a conceptual view of group membership,
not a claim that the program creates separate table objects at that point.
The real-data diagram tests check every group's row and window counts against
the pipeline, including the procedure without validation.

Every displayed output shape in Data, Preprocessing, the temporal stage and
the graph layers has the same **i** beside it. Its card names the output and
explains the dimensions in order, including the meaning of `B`. This includes
the sensor graph on the side branch and the separate window-summary outputs.
For recurrent networks, the card distinguishes a separate history for each
sensor from the combined window–sensor dimension used by a shared network.
After flattening, the card describes one list per window; after prediction,
it describes one value per window. The compact shape stays on the arrow.
The renderer checks cover every temporal option, both recurrent sharing
choices, the graph branch and the data lanes, using the real stage descriptions.

Nothing in a flowchart is typed in by hand as a number. `stage_detail()` counts
the rows and engines from the NASA files, runs the real preprocessing for the
windows and the operating conditions, and builds the real network for the
shapes and the learned numbers, reading them from `layer_summary()`. Of a
preprocessing run it keeps only those counts, the sensor graph, three example
rows with their changed readings, and three window ranges, never the full
tables or windows, for the last sixteen groups of settings. It runs one at a time, so
a second request for the same settings finds the first one's answer; the
sensor graph and its rescaling are not part of what it is kept under, since
neither changes the preprocessing, unless the graph is built from the data.
FD004 takes several seconds; while a new answer is on its way the old one stays
on screen with its coloured parts, the links and the tags, turned grey, which
keeps every text at its contrast, and "Updating…" appears beside the step's
name, so nothing on the page moves. The grey is made by giving those colours
grey values, not by a filter over the whole flowchart. A filter, a visual
effect the browser applies to an element and everything inside it, would also
make the flowchart the frame an i's card is positioned against, in place of the
browser window, and the pipeline's column would then cut the card off at its
edge. The correlation
graph is built
from the training engines here, where the preview uses the paper's graph in its
place, so its box can say which sensors it leaves alone and which it makes
identical, and whether every seed of a run gets the same graph: only when
engines are held back, each seed drawing its own, do the graphs differ. On the
paper's own graph that check finds three groups of sensors whose rescaled rows
are identical, so the layers after it can read each group only as a sum (audit
item D-1), and four pairs of sensors further apart than three graph layers
reach, which only the fully connected layer combines. A missing file is never
remembered: once the NASA files are put in place, the next request counts them.

Above the form, on a narrower area, the overview stands in a row when its boxes
fit, and that is measured, not guessed from the width: when they do not fit,
the words "Remaining life" are dropped first, and then the boxes stand in a
column, where the words come back. The names differ in length, "LSTM" against
"Window summary", so no one width could decide it. Beside the form the boxes
always stand in a column, however wide the column has grown, since there they
share the form's height.

Inside the diagram and settings scroll areas, an i's card
is positioned relative to the browser window rather than to the i: the
scroll area's boundary would otherwise cut off whatever passed its edges. The
card opens under the i, or above it when the window has no room below,
follows the i when its area or the page scrolls, and closes once the i has
scrolled out of view.

The pipeline comes first in the page's order for keyboard and screen reader
navigation, although beside the form it is drawn on the right. The same
order holds when it stands above the form. In each tab strip, only the
selected tab is a Tab-key stop. Arrow keys, Home and End follow the visible
order. With Alt or Ctrl held they are left to the browser, where Alt with
an arrow goes back or forward.

"Pipeline", or Escape pressed inside the pipeline or with nothing focused (no
control selected for the keyboard), leads back to the overview, with the
keyboard's focus on the box that was open, or on the + that would put it back
when that box has since been taken out. Escape first closes an i's words, if
any are showing; pressed in the form, it leaves the flowchart alone. A value
that links to one of the graph layer widths puts the focus on that layer's own
number field. When a new answer replaces a flowchart's steps, the focus stays
with the button it was on, or moves to the one that took its place: after the
sensor graph's cross, to the + that puts it back.

The detail heading is centred across the whole panel, independently of the
back button at its upper left. The preprocessing response retains the real
example rows, their source file and their remaining life before the ceiling
is applied. These records support the worked-example checks; they no longer
appear as an opening table in the diagram. The checks compare remaining life
before and after the ceiling against the file, including a changed ceiling.
Sensor readings are not capped by this operation.

The words were written from an account of each stage read out of the code and
then checked against it by a second reader, not from the paper: where the code
and the paper's figures differ, the flowchart follows the code. Tests hold the
parts that can drift: the learned numbers of the temporal and graph boxes add
up to the network's own count, what leaves the temporal box is what enters the
graph box, every linked value names a setting the form has, a changed value
never carries its default's tag, a shared network is never tagged as the
paper's, nothing held back means no held-back windows are spoken of, the
rescaled graph's row sums are said as measured, a count of one takes a singular
noun and verb, the data and preprocessing counts equal what the loader and the
pipeline produce, and the sensor graph is the only step of the graph box whose
value links to the sensor graph setting, which is what puts the cross and the
+ there.

### Why the page never computes a result of its own

The easy design would train in the server and draw the number. It would also
break the two rules this project leans on hardest. A number that appears in a
browser and is never written down with the commit that produced it cannot be
quoted or reproduced (rule 3a of `CLAUDE.md`, and finding F-09 records what
happened here the one time that slipped). And a page that answers quickly
invites one-seed numbers, which rule 3 forbids as results.

So the page does not train. It starts **`scripts/train.py`** — the same script,
with the same arguments, that anyone would type, and the job's card in the Jobs
tab shows that command. What the run produces lands in `reports/` with its
commit in its directory name, exactly as if it had been typed. An explanation
is `scripts/explain.py` in the same way, and lands inside the run it explains.
The command is handed to the operating system as a list of separate arguments,
never as one line of text for a shell to split, so no setting typed into the
page can become a second command.

Fewer than five seeds is allowed, because trying things out is the point. It is
marked where it matters: above the Train button before the run, as a
warning-coloured seed count in the list of runs, and among the cautions on the
run's own page.

### What the design tab shows before anything runs

Some things need no training, and the page shows them as the settings change:

- **The network these settings build**, built for real by `models/`, with how
  many numbers it learns and, folded under it, each layer's output shape and
  count. For the paper's LSTM stage at hidden size 32 that is 124 482; for the
  w/o LSTM network, which keeps only each window's last cycle, it is 61 729.
  The rows are `ESTGNN.layer_summary()` as it comes, one per row of Table 4.
  The temporal stage has no row of its own there. What it hands to the first
  graph layer — for the paper's stage and for the w/o LSTM network, one number
  per sensor for each of the `B` windows in a batch — is what Table 4's Input
  row lists, so `layer_summary()` counts the stage's learned numbers on that
  row and, when the stage is the LSTM or the GRU, names it; the page shows
  that as "Input from LSTM" (`models/README.md` explains the row). Until
  2026-10-03 the summary listed the stage as a row of its own and this page
  joined the two rows itself; the rows it shows did not change. Settings the
  network refuses — thirty raw cycles handed straight to a graph layer, for
  one — are refused with the network's own message.
- **What stops or qualifies the run**, directly above the Train button: that
  PyTorch or the NASA files are missing, the network's refusal, how many test
  engines are shorter than the window and will be left out (counted from the
  real file), and two cautions about settings that conflict — fewer than five
  seeds, and the learning rate that waits for the held-back error to stall with
  no engines held back. Those two are here because the settings involved sit
  under tabs that may not be the one on show, and "Set these settings up again"
  on a stored run can bring either in without the reader opening a tab.

The cautions come from one function, `caveats()`, and each carries a `where`:
`"run"` for a caution that qualifies a stored run's numbers, which the run's
own page lists in full, and `"design"` for the two above. The form offers no
graph drawn at random, but a stored run trained on one from the command line
(`--graph random` or `--graph rewired`, assumption A-41) gets a caution saying
whether every seed drew its own graph or one graph served them all, and "Set
these settings up again" on it keeps the form's own graph and says so. The
same holds for any recorded choice the form does not offer. A temporal stage
the form does not offer takes its own sizes with it: the form's default stage,
the LSTM, comes back with the form's own sizes too, so that one stage's size is
not read as another's, and the message names each setting it reset.

The temporal convolutional network (TCN, assumption A-43) is one of the form's
temporal stages, "TCN, one per sensor". Its width, how many values each of its
filter layers calculates at every cycle, is the "Hidden size" setting. Its
filters are always two cycles long, in four blocks: the defaults of
`scripts/train.py`, whose `--temporal-kernel` and `--temporal-levels` the form
does not offer, so the command it shows never names them. "Set these settings
up again" on a TCN run keeps the stage and its sizes; on a run trained from the
command line with other filters it sets the form's two and four instead, and
says so. The Design tab draws the stage as one step, "One TCN per sensor" or,
with one network for every sensor, "One TCN for all sensors", followed by the
conversion to numbers per sensor that the LSTM ends with too. Read more on the
TCN step, in either form, opens the TCN's worked example on the Temporal algorithm page
(`docs/learn/09_temporal.md`), which follows one sensor through two small
untrained blocks on engine 1's real readings. Run history lists a TCN run as
"TCN 16", with its
width as an LSTM run is listed with its memory size (`stageName` in
`assets/playground.js`). Its Settings part names the stage "TCN" and leaves
whether one network serves every sensor to a line of its own; it calls the
width "Values per cycle (width)" rather than a memory size, adds how many
cycles one filter reads and how many blocks of filters there are, and does
not call those settings unused. The run list's More filters and the comparison
of two runs give those two settings the same names, file them with the
temporal stage, say they do not apply to a run of another stage, which records
neither, and name the hidden size "Hidden size, or a TCN's width" whenever a
TCN is among the runs in view. A TCN run's page carries the caution that the
paper's own network has no TCN, so that the stage itself is this project's
choice as well as its sizes and the conversion to one number per sensor; the
TCN row of the paper's Tables 7 to 10 is another published network (Liu et
al., 2023, the paper's reference 53). Sharing one TCN across the sensors adds
a note that this departs further from the paper, which gives each sensor its
own LSTM. One graph serves
every seed only when the same engines are held back for all of them: such a
graph is drawn from the seed the data is prepared under, and with no engine
held back every seed is prepared under its own. `scripts/train.py` therefore
refuses "Same held-back engines for every seed" with these graphs when nothing
is held back. The playground's check of a request, `validate_settings`, refuses
the same combination in the same terms (`fixed_graph_refusal` in
`settings.py`), so that it would be stopped before a job starts should the form
ever offer these graphs; and `caveats()` gives that refusal, not "one graph
served them all", for those settings. Until 2026-10-03 the caution said one
graph served every seed whenever the box was ticked, with engines held back or
not; a review of the change found it the same day. Most cautions are
`"run"` only, because on the design tab the i beside the setting already says
the same thing, while a stored run's page shows no settings and the caution is
the only copy there.

### Which row of the paper a run is set beside

Removing one part of a model to see what it was worth is called an
**ablation**, and the pipeline makes all three of the paper's Table 11. The
cross on the temporal stage's box keeps only each window's last cycle, which
is the w/o LSTM row's stage, and the box leaves the flowchart. The **physics
prior** is the paper's own sensor graph, the matrix of its Table 3, which the
authors built by hand from how a turbofan engine works; the form calls it "The
paper's physics graph". It is not drawn on the overview, whose boxes are
stages; it is the first step of the graph layers' own flowchart, "Sensor
graph", and the cross on that step joins every sensor to every other instead,
the w/o Physics prior row's graph. The cross on the graph layers' box (GCN,
for graph convolutional network, the paper's name for them) takes the three
graph layers out, the w/o GCN row's network, and the box leaves the flowchart,
which then runs from the temporal stage straight to the remaining life. Each
cross leaves a dashed button in its place that puts the part back as it was,
however it was taken out: a GRU, the smaller recurrent network this project
offers beside the LSTM, comes back as a GRU.

What a network without graph layers does instead is this project's choice,
because the paper names its w/o GCN model and never says what took the
layers' place: nothing does. Each sensor's numbers from the temporal stage are
laid end to end in one row and go straight into the first fully connected
layer (assumption A-42). With the default LSTM stage, which hands on one number
per sensor, that row is 14 numbers long, where the graph layers would have
handed on 14 x 32 = 448. No sensor then receives anything from a connected
sensor, so the sensor graph is never used: the Graph layers tab keeps its
sensor graph, rescaling and layer-size controls in view, faded and out of use
(a note saying why was taken out on 2026-11-14 at the author's request), and
the training command leaves out the
layer-size and offset flags and adds `--spatial none`. The default network's
command is unchanged, word for word.

(Corrected 2026-11-13: this section said the graph layers' box had a cross
drawn faint that did nothing, because a network without graph layers was not
built here, so "w/o GCN" had no settings. The network code can now leave the
graph layers out, so the cross works and the row below has settings.)

The third choice under Graph layers, "Three graph layers with labelled
connections (R-GCN)", is not in the paper either (assumption A-46). It keeps the
three graph layers, labels each of the paper's 41 connections with the step of
its construction that joins the pair, and gives each label, and each sensor's
tie to itself, its own learned multipliers. Which label each connection gets,
and where each label comes from, is listed in `graph/README.md`, under "Labels
for the connections"; the layers are explained in `models/README.md`, under
"Graph layers with labelled connections". So that such a network is never
taken for the paper's, it is named apart wherever it appears: the graph
layers' box on the overview reads "R-GCN" instead of "GCN", the run's summary
line and its name in the job list, the run history and the list of runs to
explain add "R-GCN", the flowchart has a step "Label the connections" after
the rescaling and names the three layers "Labelled graph layer 1" to "3", the
training command adds `--spatial rgcn`, and a stored run's page notes that the
labels and the layers are this project's, so no row of the paper applies. It runs on the paper's physics graph,
because the paper's labels belong to that graph's connections, and on Zhou et
al.'s graph, whose connections are labelled with the physical process whose
rule joins them (assumption A-51; since 2026-12-06). That makes it the one way
to have labelled connections on N-CMAPSS, and the list offers it there. With
any other sensor graph the form refuses the run and says why. Explaining such a run offers
all three methods: the walks through the sensor graph pass each connection's
share through its own label's table (assumption A-53).

A stored run is set beside one row of the paper, decided by what its settings
remove, one part at a time, the way the paper's Table 11 does. A run stored
before the graph layers could be left out recorded no such choice; it had
them, and is read as having them.

| Temporal stage | Graph layers | Sensor graph | Published row |
|---|---|---|---|
| LSTM | in | the paper's | ESTGNN (Full), Tables 7 to 10 |
| w/o LSTM | in | the paper's | ESTGNN w/o LSTM, Table 11 |
| LSTM | in | every sensor joined | ESTGNN w/o Physics prior, Table 11 |
| LSTM | out | any: it is not used | ESTGNN w/o GCN, Table 11 (16.42 RMSE on FD001) |
| anything | in, with labelled connections | the paper's | none: the paper's connections carry no labels, and none of its rows has a set of multipliers per kind of connection (assumption A-46) |
| w/o LSTM, or any stage but the LSTM | out | any | none: two parts removed at once |
| w/o LSTM | in | every sensor joined | none: two parts removed at once |
| anything | in | the 41 most correlated pairs | none: the paper describes no such graph for its network and never says what its w/o Physics prior row used, and this project sets only every sensor joined beside that row |
| anything | in | Zhou et al.'s physics rules | none: the paper describes no graph from another study's rules for its network, for the same reason (assumption A-45) |
| anything | in | 41 pairs picked at random, or the paper's graph rewired | none: the paper describes no such graph and never says what its w/o Physics prior row used, and this project sets only every sensor joined beside that row |
| anything else | in | the paper's or every sensor joined | none: the paper has no row for the stage |
| not recorded, in an older stored run | either | any | none: no row can be chosen |

(Corrected 2026-10-03: the row for the 41 most correlated pairs said "the
paper builds no such graph". It describes none for its network, but it never
says what replaced its graph in the w/o Physics prior row, so whether that row
used one cannot be told from it. Found by a review that flagged the sentence as
unsupported.)

The list of runs gives that row's root mean squared error (RMSE: the square
root of the average squared difference between the predicted remaining life
and the test label, the remaining life capped at 125 cycles (assumption A-02),
in cycles; corrected 2026-10-03 from "the true remaining life", found by a
review of the capped-label wording) in its Paper column, and a run's own
page names the row and sets its figures beside the run's, or gives the reason
from the table's last column. The design tab names no row: the pipeline already
shows which parts are in, and the paper's number belongs beside a result, not
beside settings that are still being chosen.

### Where each default comes from

Each settings section has an i beside its title. Individual controls and
choices have no separate icons. Pointing at the title's i or reaching it with
the keyboard shows a small card in two parts. First, in plain words, what the
section's settings are for: the problem they answer and what changing them does to the run,
written for a reader who has never met the method, so that they can tell
whether to touch it. Then, under a thin line, a tag saying which of four
things set the default, because that is the distinction the thesis depends
on, and a few words on why. Sections without a source, such as **Device**,
have only the explanation. The author asked for the order on
2026-09-26: the card beside "Sensor scaling" had said only where the default
came from, and never what sensor scaling is for. Choosing the i keeps the card
open, and only then can the keyboard reach a link in it; the card closes once
the focus moves on, or with Escape. The form itself shows only names, so it
reads as a list of choices rather than a list of citations.

The plain words are held in `FIELDS` in `settings.py`, as each setting's
`about`, and as the option's `about` for descriptions of particular choices.
Each was checked against the code it describes, never against the paper,
which is the tag's business, so none of them carries a table, an equation or
an assumption's number. A flowchart step's i has the same two parts: what the
step does, then the tag.

**Accuracy review, 2026-09-26.** The cards were checked again against the
functions that prepare the data, build the network, train it and explain its
predictions. Source labels were checked against the original paper. The
review corrected several claims: capping answers cannot increase squared
prediction errors, but it does not guarantee that every reported measure
improves; a constant training target does not mean an engine stops wearing
out; and replacing one sensor at a time does not generally divide the
prediction into shares that add up. Keeping the same engines held back across
runs also excludes one source of variation, without guaranteeing a smaller
observed spread in every experiment.

The follow-up on 2026-09-27 also corrected the description of learning rate:
it scales an update, rather than specifying its complete size. The training
algorithm uses how error changes with each learned number and the history
of those measurements too, as the [Adam documentation](https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html)
describes. Repeated seeds measure variation between runs, rather than the
uncertainty of a particular engine's prediction. The graph-route card now
states that its shares start at the temporal stage's output; it no longer
claims the network is never evaluated again. The smoothing example's
arithmetic uses the weight selected on screen, checked on real FD001 rows
at both the default weight and a changed one in `tests/test_examples.py`.

The short explanation states what goes in, what the operation does and what
its output means. The source line separates published instructions from
project choices. Details and worked examples remain behind **Read more**.
For sensor explanations, the implementation in `explain/shap.py` and
`explain/occlusion.py` determines the precise meaning of a contribution.
The general distinction between explaining a prediction and establishing a
physical cause also follows the
[SHAP authors' explanation](https://shap.readthedocs.io/en/latest/example_notebooks/overviews/Be%20careful%20when%20interpreting%20predictive%20models%20in%20search%20of%20causal%20insights.html).

| Tag | Meaning | Example |
|---|---|---|
| Paper | the paper prints the value | 200 passes over the training data, Table 6 |
| Our choice | the paper is silent, so a numbered assumption chose | the label ceiling of 125 (assumption A-01) |
| Project rule | neither: a rule of this repository | five seeds |
| Not in the paper | an option offered for comparison | the GRU stage |

Every card ends with **Read more**, a link that opens, in a new tab, the part
of the documentation that explains the setting, the option or the step: the
section of a Learn page, of a folder's README or an entry of the assumptions
log. `_READ_MORE` in `settings.py` holds the settings and option destinations.
Diagram cards use `_STEP_DOCUMENTS`, which pairs each displayed operation name
with its taught page. `_STEP_HEADINGS` adds the stage number where the page
uses one; the operation's name stays the same. Each destination explains
**Input**, **Function**, **Output** and a worked **Example** from real FD001
readings. For example, **Calculate training labels** opens that section of
**Data**, where the subtraction from an engine's final recorded cycle is shown
before the separate ceiling operation. Temporal alternatives each have their
own section, so keeping a reading cannot accidentally open the explanation of
a calculated memory state merely because both use the same picture.

**Correction, 2026-09-29.** Diagram cards previously reused broad topic links,
and a card connected to a setting could replace its operation's explanation
and link with that setting's help. The diagram now keeps the operation's own
text and tutorial link; its clickable values still open the related settings.
The number of values produced by the temporal conversion remains in the
diagram's detail, while its name, **Turn into numbers per sensor**, stays the
same as its documentation heading when that setting changes. Tests render the
actual cards and check the links, headings and tutorial labels across the
available stages and changed settings.

The Data, Preprocessing, Temporal algorithm, GNN, Architecture and training,
XAI, Dynamic SHAP and GNN-LRP pages integrate each example into its numbered
stage: intuition and the figure first, then a Process with complete sample
input and output tables. Input, Function and Output teach the information and
the general transformation, without naming the implementation. An expandable
**Example in Python** follows the conceptual calculation and precedes the
output. Its code blocks run in page order, and the example
tests check every table cell against those calculations on FD001. Older section
bookmarks are redirected by `DATA_MOVED_SECTIONS` in `app.js`, so merging the
earlier duplicate sections does not leave their links pointing nowhere.
The temporal tutorial uses four real FD001 cycles and one value per memory
list, so all readings, gates and memory updates can be shown. Its recurrent
parameters come from a fixed initialization and are not trained. The architecture
tutorial likewise uses an untrained teaching network with graph widths of
3, 2 and 1 and a fully connected width of 3. These teaching widths keep every
input, multiplier and output visible; they do not change the project's defaults.
The saved-model walkthrough remains on the Worked examples page, separate from
these calculations. Shared and separate recurrent networks have distinct
examples, while duplicate last-reading and average sections now have one
destination each.
The XAI tutorials share one small untrained network and real FD001 test-engine
readings. The overview compares explanation units; Dynamic SHAP follows every
sensor combination and its contribution; GNN-LRP follows every route and the
checks made by changing which sensors remain connected. Each page shows all
values in its reduced example. These arithmetic demonstrations are separate
from conclusions about trained models. The earlier XAI overview's section
links go directly to their current subpage sections through `XAI_MOVED_SECTIONS`.
Document navigation waits for its figures before aligning the requested heading;
otherwise an image arriving later could push the linked section off screen.

An introduction marks the start of each page's algorithm, whose steps begin
at 1. The step number appears in a badge in the article; earlier numbered
addresses redirect to their new sections. Wider gaps and dividers separate
stages and their operations. Process has a distinct heading, followed by
Input, Function and Output headings. These details remain in the article;
the right-hand contents and the folded contents on smaller screens show only
sections and subsections. Plain step numbers, regular-weight text and an
unfilled active link keep the contents visually secondary to the site navigation.
These treatments use the site's existing colours and fonts in both themes.

A card is drawn over everything around it: each grid of settings is
drawn by the browser in a layer of its own, since the layout's width rules
measure it, so while a card shows, the setting, the grid and the group that
hold it are lifted above their neighbours; before, a switch and an i of the
next group showed through it.

Design a run keeps the source notes and tutorial links in the section-title
cards and the corresponding diagram operations. Its radio choices no longer
open individual cards when reached with the arrow keys. In **Explain
predictions**, options still have their own cards: the radio button opens its
description for keyboard users, and the icon is not an extra Tab stop.

A pass over the whole training set is what PyTorch calls an **epoch**; the page
says "pass" throughout.

The training procedure is the first choice in the Training step: **the
paper's procedure** (nothing held back, every pass, the final weights) or
**held back, best pass** (a fifth of the training engines held back, and the
weights of the pass that scored best on them restored). It is the only control
for those two things; while the second is chosen, the share of engines held
back and how many passes may go by without improvement sit under it. It does
not set the number of passes, which is the next setting in the step. The two
things are one choice because on FD001 it changed what the LSTM stage was worth
from 3.19 cycles to 0.77 (finding F-16).

### Jobs: one at a time, and what stopping means

A `JobManager`, the queue behind the page, runs one command at a time in the
order they were asked for. Two trainings at once would compete for the same
processor and both finish later. Each job has a folder in
`reports/.playground/` holding the settings file it wrote, everything the
command printed, a progress file of one JSON line per event — a pass
finished, a seed finished, a window explained — and, since 2026-09-16, a
`job.json` with its name, its command and how it ended. The page reads the
progress file every two seconds while a job is live, to draw the progress bar
and the held-back error of the current seed. The folder starts with a dot so
the run listing never mistakes it for a run.

A job's name is built by the server alone, in `job_label()` for a training run
and `explanation_label()` for an explanation — "FD001 · LSTM 32 · physics
graph · best pass · 5 seeds", "Exact Shapley values · engine 5 · seed 42" — and
the same way for a job this server started and for a folder read back from
disk, so one job never appears under two names. A folder read back that asked
for no particular engine takes the engine from the explanation it stored.

The job running now is shown in one line above whichever tab is open, with a
Stop button, and nothing at all when nothing is live, so the tabs never move;
the line is hidden while the job's own row is on screen in Run history. Run history has
no separate list of jobs. A job is a run or an explanation that has not
finished, so every job that is waiting, running, failed or stopped is a row of
its own at the top of the Run history tab it belongs to, training runs or
explanations, with its state, its bar and what is happening now, its last
printed lines when it failed, and Stop or Remove; a finished job is its stored
run or explanation, listed below. The Run history tab's badge counts the jobs
running or waiting. While Run history is open its job rows follow each poll: they
are drawn again only when a job comes, goes or changes state, and otherwise
only their bars and lines move, so a filter being used keeps its focus. The
author asked for the two lists to become one on 2026-09-26, having found no
difference to tell them apart by. Run history holds
every job this server ran and every one an earlier server left on disk, read
back from its folder. A job whose server stopped before it finished is listed
as interrupted, since a run writes nothing until its last seed is done. One
that **another server is still running** is listed as running instead, and
refused for removal: every job writes down the number of the process running
it, and a server that finds that process still alive knows the command is
writing into that folder at this moment. Without that check the job would read
as ended, and removing all the ended ones would delete the folder from under a
running command. A job that has ended
can be removed; removing one deletes its folder under
`reports/.playground/` and nothing else, so the run or explanation it wrote
stays where it is.

**Stopping a job writes nothing to `reports/`.** `scripts/train.py` keeps every
seed's weights, curves and predictions in memory and writes them only when the
last seed has finished, so a run stopped part-way leaves no directory that could
be read as a finished one.

**A short message is shown only where nothing else says the same.** "Run
queued." and "Explanation queued." appear only when the line above the tabs is
scrolled out of sight:
that line does not stay on screen, while the column holding the Train button
does, so a reader who has scrolled down to it would otherwise see nothing
happen. A job that ends is
announced by name unless its row is on screen, where it changes in front of
the reader. One trap here: a job is announced when a poll finds it ended
after an earlier poll saw it live, and a short explanation can finish between
the request that starts it and the next poll. So a job this page started is
also announced when the very first poll already finds it ended.

### A run, and two runs

An opened run shows one part at a time, chosen in a row of tabs under its
name: **Overview**, **Charts**, **Explanations** and **Settings** (since
2026-11-14; before that the whole run stood in one column). The Settings part
shows **Settings used for this run** and the run's folder under `reports/`. Three
groups show data preparation, temporal and graph layers, and training. They
read the saved preprocessing configuration, saved model configuration and
each seed's training configuration. Training values shared by all seeds appear
once; differing values name each seed. A seed without a training file uses
the recorded summary where available, visibly labelled as such. Missing
settings say **Not recorded**, never the current form's defaults. Zero,
false and null retain their distinct meanings. A saved but unused recurrent
setting remains visible, with a note when the temporal route does not use it.

The run record shows the stored split policy, stopping policy, reported
weights, code version and completion time. The split is shown as it happened:
a run that held no engine back is shown as having no split, and when its
record says otherwise — every such run stored before 2026-10-03 recorded
`varies_with_seed` (audit item D-4) — the recorded value is shown beside it.
Comparing two runs reads the split by the same rule, so two runs that both
held nothing back never differ in it. The ASUE card adds how many
engines the run predicted early, on average over its seeds, when the run
recorded it (since 2026-10-03); with none, ASUE has no value (assumption
A-39). An expandable source record keeps
every saved field accessible, including notes, additional configuration keys,
the launch command and software environment when the run recorded them.
The API's `recorded_summary` and `recorded_model` preserve the saved mappings;
`per_seed[seed].training` holds that seed's complete training settings.
Grouped study runs retain their full path below `reports/`, so opening or
revisiting two runs named `reference` does not mix up their records.

The **Explanations** part lists what is stored in the run's `explanations/`
folder, newest first: the method, what was explained, the seed, the number of
windows, when it finished and the commit that made it. The tab carries their
number. A row opens that explanation in Explain predictions. None of an
explanation's values is repeated on the run's page, because what they mean
is read from the charts' own axes and legends, where the explanation is opened.

The Overview holds the four results and, under them, the notes that qualify
them, so a note is never on another part than the numbers it is about. One
line under the results names the paper row they are compared with and which
direction is better for each measure. A measure the paper prints no value for
says so in its own tile, except where that line already says the paper prints
RMSE only. The Charts part, which also shows results, starts with one line
that counts the notes and leads to them.

**How to interpret this run** gives each comparison note a descriptive title
and a separate background link. Its columns use the available width, becoming
one column in a narrow panel. The notes qualify the results; they do not
stand in for the actual recorded settings. The test-label note appears only
when capping was recorded, and an unknown weight-selection policy is labelled
as unknown rather than being described as the final pass.

**Correction, 2026-11-14.** For a run stored before a run's summary kept its
training settings, the Settings part said "Not recorded" for the way the
learning rate comes down, although each such run's `summary.json` holds it
under `lr_schedule`. It was found when the filter for that setting listed a
value for all 139 stored runs while the Settings part of 42 of them showed
none. The part now shows the summary's value, marked "(run summary)" like
every value taken from there.

**Correction, 2026-10-01.** Run history previously showed only a few settings
in badges and never exposed the complete per-seed training files. Inspecting
those saved files showed that information such as the optimizer, device and
stopping threshold was available but missing from the UI. The settings groups
now show it; tests compare the API response with the files written by a real
FD001 training run and check missing, disabled and differing settings in the UI.

Each list shows ten rows a page, with the way to the page before and the page
after and which rows are on show, "11–20 of 34". Its filters stand above it,
each a name over a menu that starts at "All". The first row of the training
runs asks what a run is, in the order of the pipeline: the sub-dataset, the
sensor scaling, the temporal stage, whether the network has graph layers, and
the sensor graph. After these come where the weights were taken from, the best
pass or the final one, and a switch for five seeds or more. The explanations'
first row asks for the method and for what was explained, and then repeats
those five menus for the network the explanation is of, under the same names
and in the same order. A menu offers the values the stored rows hold. Two
offer every choice of the form instead, the sub-dataset and the graph layers,
so a network without graph layers can be asked for, although none of the 144
runs stored on 2026-11-16 was trained without them and that choice lists
nothing. A job's own settings are not kept with it, so a job row answers only
to the state. Changing a filter goes back to the first page and leaves the
focus on the filter. A row of the explanations opens that explanation in the
Explain predictions tab.

The first rows were rebuilt on 2026-11-16 at the author's request. Until then
the runs' first row held the sub-dataset, the temporal stage, the sensor
graph, the weights, the state and two switches, and the explanations' held the
method, what was explained, the sub-dataset and the state, with no More
filters under it. The sensor scaling moved up from More filters, and the graph
layers got a menu, because no menu could ask for a network without them. The
state and the switch for runs that kept their weights moved down, under More
filters: both ask about the stored record, not about what was trained.

**Correction, 2026-11-14.** The State menu could not be set back. Its "All"
wrote the value `all`, while both lists asked whether the state was `any`, the
value they started at. So choosing "Finished" and then "All" again left both
lists empty until the page was loaded anew. A browser check that sets every
menu and sets it back found it. The menu and the lists now share the one
value, and a test sets the state and returns to "All".

#### More filters: one for every setting the rows differ in

The first row filters by six of a run's settings. A run records many more,
on how the data was prepared, how the network was built and how it was
trained: up to 36 in one run, in the example below. Under the first row
stands a button, **More filters** (since 2026-11-14), which opens a panel
between the filters and the list with a menu for each of the others. The
panel follows four rules.

1. **Only what a run recorded.** Each run in the list carries `parameters`, a
   mapping from a setting's name to the value the run's own files hold (see
   `list_runs` below for the names). A setting a run never wrote is absent from
   the mapping. Today's defaults are never put in its place, for the same
   reason a run's Settings part says "Not recorded": a default describes the
   form as it is now, not the run as it was trained.
2. **A menu only where there is something to choose.** A setting gets a menu
   when the runs that recorded it hold two values or more. A setting with the
   same value in every run that recorded it gets none. Until 2026-11-16 such
   settings were listed at the foot of the panel with their value; the author
   had the list taken out, so the panel now holds filters and nothing else.
3. **"Not recorded" is a choice.** Where some runs recorded nothing for a
   setting, its menu ends with "Not recorded", which leaves exactly those runs.
   Without it the older runs would vanish under any choice and could not be
   asked for.
4. **The design form's names, words and groups.** A menu is named as the
   Design form names that setting and offers the form's words for each value
   ("Off" for smoothing left empty, "32 · 64 · 32" for the three graph layers'
   sizes), and the menus stand in the form's groups, in the form's order. A
   setting the form has no control for takes the name a run's Settings part
   gives it, such as "Parameter update rule". The settings the first row asks
   for are not repeated. The commit that made a run has no menu: it is part
   of the run's record, not a setting, and the group "Run record" that held
   it for an hour on 2026-11-14 was taken out the same day at the author's
   request. The list's last column still shows each run's commit.

A worked example, on the 144 runs in the `reports/` folder this was measured
against on 2026-11-16. That folder is not committed, so another copy holds
other runs and shows other menus. One run recorded between 18 and 36
settings, its commit among them. Besides the commit and the six the first row
asks for, the runs recorded 30 between them. Of these, 18 hold two values or
more and have a menu, and 12 hold one value and have none: the window of 30
cycles in all 144 runs, for instance, and the update rule `adam` in the 102
that recorded one. The first learning rate is 0.001 in 94 runs, 0.0001 in 4
and 0.01 in 4, and 42 runs recorded none, which makes 144. Its menu therefore
reads:

```
First learning rate:   All | 0.0001 | 0.001 | 0.01 | Not recorded
                              4        94      4      42 runs
```

Choosing 0.01 leaves 4 rows, and the line beside the button changes from
"144 runs" to "4 of 144 runs". Choosing "Not recorded" leaves the 42 runs
whose files hold no training settings. Each of them finished on or before
2026-09-09, and each of the other 102 on or after 2026-09-14.

How a choice is compared: the page writes each recorded value as JSON text,
so the number `0.01` becomes `0.01`, the word `zscore` becomes `"zscore"`
with its quotation marks, a setting left empty becomes `null`, and a list
keeps its brackets. A run passes a filter when its text for that setting
equals the chosen one. The runs that recorded nothing are given the bare word
`unrecorded`, which no JSON text can equal, because JSON would write that word
with quotation marks. This keeps three cases apart that look alike: smoothing
switched off (recorded, and empty), smoothing never written down (not
recorded), and smoothing at 0.5.

A filter in use is outlined in its menu. While the panel is closed, each
filter chosen in it is named beside the button with a cross that removes it
("First learning rate: 0.01"), and the button carries their number, so a
closed panel never narrows the list unseen. **Clear filters** takes off every
filter of both rows and leaves the panel as it is, open or closed. If the runs
change so that no run holds a chosen value any more, that filter is taken
away, because its menu would otherwise show "All" while the list was still
narrowed.

Every group has a row of its own, its name on the left and its menus beside
it. Until 2026-11-16 a group of up to three menus took half the panel's width
in a panel at least 1240 pixels wide, which left a short group, the graph
layers' two menus for one, in the middle of the panel beside another. The last
group asks about the row itself and not about a setting: **Run** holds the
state, finished, running or waiting, or failed or stopped, and the switch for
runs that kept their weights. Both are named beside the button like any other
filter while the panel is closed.

The explanations' panel is drawn by the same code (since 2026-11-16). Its
menus are the settings of the Explain predictions form an explanation was made
with, under the form's names and in its order: the seed, how walk shares are
divided, the engine number and the step between the windows explained. Then
come the run it explains, named as the list's last column names it, and that
run's hidden size; the last group, **Explanation**, holds the state. Rule 2
holds here too. Where a setting does not apply to an explanation, its menu ends
with "Does not apply", which leaves exactly those explanations: the engine
number of an explanation of every test engine, or the walk rule of one made
with Shapley values. On the 22 explanations in the same folder: all 22 were
made with seed 42, so the seed has no menu, and the engine number is 5 in 17 of
them, 69 in one and absent from the 4 that cover every test engine, so its
menu reads "All | 5 | 69 | Does not apply".

The list of runs gives, after when each finished, its RMSE and the paper's,
then the settings that produced it, and last the commit; a narrow panel leaves
the commit out, the column least needed to read a result. The date is written
without its year ("09-14 23:39"), the column's heading says the zone, and the
full date shows when the pointer rests on it: with the result third, a phone
shows it without scrolling the table. How the weights were chosen stays at any
width, since it qualifies the RMSE beside it (finding F-16), and so does the
"files" mark beside it, the one sign that a run kept its networks and can be
explained. A run is ticked for
comparison anywhere in its first cell, a target 40 pixels square, and a click
there never opens the run.

Click a run and it opens on its own, in place of the list, with a button back
to every run; the list is long, and a run's curves and predictions drawn
underneath it were a screen's scroll away. Its charts take the panel's whole
width, as the author asked on 2026-11-14 (until then they stood in one column
no wider than 1080 pixels): on a panel of 1000 pixels or more the per-seed
chart stands beside the training curves, a third of the row and two thirds,
with the predictions under them across the whole row. Each is drawn at the
width it is shown at, again whenever that width changes: one unit of the drawing is then one pixel on the
screen, so the numbers on its axes are held to the site's smallest size, 11
pixels, and its axis names are 12, at every width. Drawn once at a fixed width
and stretched to the column, as they first were, they fell to 4 pixels on a
phone and grew to 36 at 2560. A chart drawn again replaces the old one where
it stands, with no loading line between, so a change of width, the menu
closing or a different seed chosen for Fig. 8 leaves the reader where they
were, and the focus on the control they used. Every tab's boxes take the page's whole width, as the author asked on
2026-09-26, and the words beside a chart keep a readable line length however wide the tab. A commit ending in `-dirty` had
uncommitted changes, so no committed state of the code reproduces that run;
the list colours such a commit, and its column heading says so when pointed at.

The run's predictions are drawn as the paper's Fig. 8 draws them, test engines
in order of unit number, or ordered by their label instead, which shows how the
error changes along the life. The label is each test engine's remaining life
from NASA's answer file, capped at the run's ceiling, 125 cycles by default,
when the run capped its test labels (assumption A-02); the chart then calls it
the "remaining life capped at 125", calls it the true remaining life only for
a run that left its test labels uncapped, and calls it the test label for a run
that recorded neither. In FD001, 11 of the 100 test engines have more than 125
cycles left, so a capped run draws those 11 at 125.

Tick two runs and the page lists **every setting that differs** between them,
then pairs their seeds. For each seed it takes the second run's number minus
the first's; the paired *t* statistic is the average of those differences
divided by how much they vary, and *p* is how often a *t* that large would turn
up if the true average difference were zero.

A worked case, from two runs stored on 2026-09-09 that differ in one setting
only: the w/o LSTM network, and the paper's LSTM at hidden size 32, both with a
fifth of the engines held back, five seeds each. The page computes a mean RMSE
difference of −3.189 cycles, *t* = −8.978, *p* = 0.00085 — the same figures the
assumptions log records for this pair (finding F-16), computed here by
`compare_runs` rather than copied.

If more than one setting differs, the page says the difference cannot be put
down to any one of them, and if only the commit differs, that any difference
comes from the code or the machine. And under every comparison it says what a
paired *p* does not establish: every seed is scored on the same test engines, so
it answers only whether the difference could be an accident of how the network
started, never how the model would do on engines it has not seen (defect D-8 of
the audit of 2026-09-08).

### Explanations

Explain predictions opens the run selected with "Explain this run" in Run
history, or the newest run with a saved network on first entry. The Trained
run selector lists only runs with a saved network. Changing it reloads the
available seeds and stored explanations, clears the previously displayed
explanation and engine choice, and keeps keyboard focus on the selector.
View run details opens that run in Run history. If no usable run exists, the
page points to Design a run.

The selected method starts `scripts/explain.py`: exact Shapley values,
occlusion, or walks through the sensor graph. `explain/README.md` explains
these methods.

A run whose network has no graph layers (the w/o GCN model above) is offered
only the first two, with one line under the methods saying why. A walk is a
route a sensor's number takes from one sensor to a connected one through the
graph layers, one connection per layer, so a network without graph layers has
no walks to divide its prediction among. Shapley values and occlusion only
replace a sensor's readings and watch the prediction move, which works on any
network. The server refuses a walk request for such a run too, as
`scripts/explain.py` does, and an explanation of it is drawn with no
connections between the sensors, since the network never used any.

Measured
on this machine's processor with an untrained network, one window of exact
Shapley values takes 0.07 s for the w/o LSTM network and 0.50 s with the LSTM
stage, so an engine's whole life is minutes, not hours.

A stored explanation holds one row per window: the label, which is the
remaining life capped at 125 cycles (assumption A-01; on a test engine, only
when the run caps its test labels, as the default does, assumption A-02), the
predicted remaining life, one value per sensor in cycles, and, since
2026-09-16, what
each sensor was reading at the window's last cycle, because the paper's Fig. 9
colours every value by whether the sensor read high or low and nothing else in
the file could say which. That last number is the reading **after** the noise
filter and the rescaling, not the raw one: it is what the model was given, and
it is the only version of it the stored windows hold. An explanation stored
before the readings were kept is coloured by the window's place in the sequence
instead, and the chart's colour bar says so. (Corrected 2026-10-03: this called the first
column the true remaining life. It is the label the network is scored against,
taken from the dataset's targets, and where it is capped it is below the true
remaining life of any window with more than 125 cycles left. Found by searching for the wording that
a review had corrected elsewhere.)

An explanation names the paper's figure when a chart follows one, as in "SHAP
summary plot, as the paper's Fig. 9, left." A method added by this project states that origin
once in its introduction instead of repeating "Not in the paper" on every
chart. The distinction remains visible without making each caption carry the
same warning (working rule 5).

Nothing stands between the form and the charts of a Shapley explanation,
since 2026-11-14. A paragraph used to say there what a value is, and three
notes under it said that the values add up to the prediction minus one
constant (assumption A-24), that the paper's Table 12 cannot hold the signed
values its own Equation 14 defines (finding F-08), and that a large value is
not evidence that the sensor causes the engine's wear. The author had them
removed to leave the charts the room. What each said is still in the
project: the method's own i in the form says what a value is, that the values
together equal the prediction minus the starting prediction, and that they
explain the model and not the causes of engine failure; each chart's axis
names its unit and each legend its colours; and the log holds the two entries
in full (`docs/assumptions/A-24.md` and `docs/findings/F-08.md`). An occlusion explanation
keeps one line there, that the paper does not use the method, as the guide
above a walk explanation does (working rule 5).

The button that starts an explanation ends the form on a row of its own, at
the left edge where every setting's name starts. It used to be the last cell
of the settings' grid, which put it in the middle of the form, beside "Engine
number" and above the line of the inputs.

The explanation charts share one row of tabs and one full-width viewing area.
Only the chosen chart is visible, so the engine, remaining-life curve, sensor
ranking and later views sit beside one another as choices instead of forming a
long column down the page. The engine opens first. Left and right arrow keys
move between the tabs; on a narrow screen the tab row scrolls sideways while
the chart keeps the page's available width.

One shared control sits above those tabs, outside the Engine card. For an
engine's history it is named **Engine cycle**: the number is the last cycle
of the readings used for that prediction, not a numbered block called a
“window”. For comparisons across test engines it is named **Test engine**,
and its menu shows the actual engine identifiers. Moving between test engines
does not represent time passing. The arrow buttons move to the previous or
next saved entry; the menu jumps directly to a cycle or engine. The slider
shows the endpoints and position among the saved entries, alongside the label
and the predicted remaining life in cycles. The label is the remaining life
capped at the ceiling for the cycles of one engine, which are training-file
windows (assumption A-01), and for test engines when the run capped their
labels too (assumption A-02); the control then calls it the capped remaining
life and names the ceiling, since wherever it reads the ceiling more cycles may
truly remain. Only for a run that left its test labels uncapped does it say
true remaining life, and for a run that recorded neither it says test label.

(Corrected 2026-10-03: the control, the Fig. 7 and Fig. 8 charts, the history
caption and the slider's spoken value called the capped label the true or
actual remaining life, and this section said the control showed actual
remaining life. For held-back engine 5 of seed 42 of the default configuration
the capped label is below the life truly left in 114 of its 240 windows. Found
by a review of the wording around the capped label.)

**SHAP summary** ("Occlusion summary" for an occlusion explanation; the tab
was named "All values" until 2026-11-14) is the chart the SHAP library calls a
summary plot, laid out the way that library draws it, because that is the form
a reader who has met SHAP values before will recognise. The author asked for
it after finding the earlier chart's axis, "value, in cycles of remaining
life", impossible to read. What it shows, part by part:

- **A row** is one sensor. The rows are ordered by the average size of the
  sensor's values, largest at the top.
- **A dot** is that sensor in one window, or at one test engine when the
  explanation is of the test engines.
- **A ring** is drawn round the dots of the cycle chosen with the control
  above the tabs (the engine, for the test engines): one ringed dot in every
  row. Moving the control moves the rings, and the chosen cycle is named
  beside a ring at the chart's top right, or under a chart narrower than 700
  pixels.
- **Its place along the bottom** is the sensor's value there: how many cycles
  that sensor's reading added to the predicted remaining life, right of the
  zero line, or took from it, left of the line. Both sides are labelled at the
  zero line itself, and the axis reads "SHAP value (cycles added to or taken
  from the predicted remaining life)".
- **Its colour** is what the sensor was reading there, from the lowest reading
  that sensor has in the chart (blue) through violet to its highest (red). The
  reading is the one the model was given, after the noise filter and the
  rescaling. A bar at the right names the scale, high at its top; a chart
  narrower than 700 pixels puts the same scale under itself, where it costs
  the dots no width.

The chart has no axis for time, which is the thing most easily misread about
it, because the control above the tabs chooses one cycle. Every saved cycle of
the engine has its own fourteen values, one per sensor, and the chart draws
all of them at once: for the engine of the worked example below, 240 cycles
times 14 sensors, which is 3,360 dots. Within a row a dot is placed by its
value alone, so two cycles far apart in time can stand at the same place. In
that engine `T24` added 1.99 cycles to the prediction at cycle 41 and 1.99
again at cycle 166, 125 cycles later, and the two dots sit side by side. What
the chart answers is how a sensor's values are spread and how they go with its
reading. When each value happened is what **Over time** shows, with the same
numbers drawn along the cycles; the fourteen values of one cycle alone are
what the Engine tab shows.

The rings tie the two views together. They were added on 2026-11-14, after
the author asked how this chart was temporal and whether each cycle should not
have its own. With cycle 150 of the same engine chosen, the fourteen ringed
dots stand at

```
Nc   -5.17   T24  +14.68   T50  +4.02   W31  -6.13   T30  +6.51
htBleed +7.13   Ps30  +2.33   P30  -3.64   phi  -3.58   W32  -2.77
BPR  +1.56   NRf   +1.55   Nf   +2.17   P15  -0.27

sum of the fourteen = +18.40          91.80 + 18.40 = 110.20
```

and 110.20 cycles is what the network predicts at cycle 150. (The fourteen
figures as rounded here add up to 18.39; the 18.40 is the sum before
rounding.) The 91.80 is explained in the worked example below.

Do not confuse the two numbers a dot carries. Its place is a number about the
**prediction**, in cycles. Its colour is a number about the **engine**: the
sensor's own reading. The chart exists to set one against the other. A row
whose red dots lie left of zero says that a high reading of that sensor went
with a lower predicted life in this network. It does not say that the sensor
causes the wear.

A worked example, from the stored explanation
`shap_engine_unit5_seed42_a7c23d2_20261019T125113Z` of the run
`fd001_physics_row_cap_5seed_varsplit_noearlystop_exponential_cfgba82e3_f4f40ad_20261002T170506Z`
(held-back engine 5, seed 42, 240 windows; `reports/` is not committed). For
the average training window that network predicts 91.80 cycles. For the
engine's last window, which ends at cycle 269, it predicts 3.83. The fourteen
values of that window account for the whole difference:

```
Nc   -24.15   T50   -19.17   T24  -18.46   htBleed  -13.08   T30  -11.31
BPR   -8.34   Ps30   -7.75   Nf    -3.06   NRf       -2.56   P15   -0.53
W32   +1.60   phi    +2.59   P30   +6.67   W31       +9.59

sum of the fourteen = -87.97          91.80 - 87.97 = 3.83
```

So the dot for `Nc` in that window stands at -24.15 on the bottom axis: of the
87.97 cycles between the two predictions, the method assigns 24.15 to `Nc`'s
reading. That reading is 4.29 after rescaling, the highest `Nc` has in this
engine's 240 windows, where it runs from -0.14 to 4.29, so the dot is drawn
red. `W31` stands at +9.59 in the same window with a reading of -2.16, a blue
dot right of zero. That the values add up to the difference is the property
the method is checked by (Equation 14 of the paper; see
`explain/README.md`).

(Correction, 2026-11-14: the paragraph above ended by saying that a line under
the chart gives the 91.80 of the explanation on show. That line was added and
removed on the same day, the removal at the author's request, so the page no
longer prints that number. It is stored with the explanation, as
`baseline_prediction` in its `summary.json`.)

Each sensor's row is 38 pixels tall on a screen 700 pixels wide or more (28
below that; it was 20 everywhere until 2026-11-14), so the windows that share
a value stand in a column of dots instead of on top of one another. A column
stops two pixels short of the row's edge, so two crowded rows stay two rows.

Two things the earlier chart had were dropped that day. The red frame round
the four largest sensors and the blue one round the other ten, which the
paper's Fig. 9 draws (finding F-15 quotes its caption), are gone from this
chart, because the SHAP library's plot has none and the **Sensor ranking**
tab shows that grouping. And the colour scale went from two colours to three,
because the old one was too faint on the dark page: at the dots' old opacity
of 0.8 its weakest step stood 3.01 to 1 against the light page and 2.10 to 1
against the dark one, where a drawn mark needs 3 to 1. The new scale stands
3.44 and 3.36 at an opacity of 0.9, and a test recomputes that pair from the
colours in the two files.

**Over time** holds the same numbers twice. First one chart per sensor: the
engine's cycles along the bottom, the sensor's value up the side, both with
their numbers, and the sensor's name with its value at the marked cycle above
it. Four charts stand side by side on a wide screen and never one narrower
than 340 pixels until the screen itself is; each is drawn at the size it is
shown at, so its numbers keep the page's 11 pixels. Every chart shares one
vertical scale, so a tall chart means a large value and not a stretched axis.
Until 2026-11-14 the same charts were 200 pixels wide with no numbers on
either axis.

Under them is one chart in three dimensions, with the axes Features, the
value (called SHAP value for exact Shapley values and Occlusion value for
occlusion) and Cycle. Each sensor is a ribbon running along the cycles, as
high as its value, blue above zero and orange below. The ribbons are not
joined into a surface: a surface would draw values between two sensors where
none exist. The chart is drawn without perspective, meaning nothing shrinks
with distance, so two heights can be compared from front to back; the price
is that it looks flatter than a photograph would. A ribbon hides most of what
stands behind it, which keeps fourteen noisy lines from mixing into one grey
mass, and that is also the chart's limit: a value behind a taller ribbon
cannot be read until the chart is turned. Dragging turns it, the arrow keys
do the same while it holds the keyboard, and a double click or Home returns
it to its first view. A sideways drag turns it on a touch screen while an
up-and-down one still scrolls the page. The charts above it remain the place
to read a number; the 3D chart shows the shape of all fourteen at once. The
paper's PDF could not be opened where this chart was written, so its caption
does not say whether the paper has a figure like it.

**Wherever a sensor's name is drawn in an explanation**, resting the pointer
on it shows what the name stands for: "T24, Temperature leaving the
low-pressure compressor". The words are the ones the engine drawing already
used, from `engine-view.js`, whose sources are named below. Where the name
stands beside a number, the tooltip adds it as a second line. The same
tooltip shows when the keyboard reaches a marker on the engine. It covers the
engine, the dots, the ranking, the charts over time, the 3D chart, the heat
map of test engines and the small graphs of the paper comparison. Since the
tabs of a walk explanation were rebuilt, later the same day, it also covers
every sensor they name: at each position of a walk, in a group, in the order
the check took the sensors in, and in the picture of the average connections.

Dragging updates the visible engine or graph, the selected-cycle marker on
the remaining-life chart, the value each chart over time gives in its heading,
the dots on the 3D chart, and, for a walk explanation, the score written as a
sum, the mark of the chosen cycle or engine on the chart under it, and the
curves of the check, without waiting for release. Only the changing content is
replaced, at most once per browser drawing frame: the slider itself, selected
sensor, graph layout and expanded calculation details remain in place. On
switching chart tabs the newly visible chart uses the current selection.
Overview charts still include all saved cycles or engines; the selector does
not filter their data. These controls read stored results, so moving between
them does not run the model again or interpolate unrecorded cycles.

The guide above a walk explanation names the numbers beneath the sensor labels
in the Engine tab, explains their signs and units, and tells the reader how to
select a sensor. Its paragraphs use the full available width. The calculation
and its checks sit under “How this explanation is calculated and checked”. That
section includes the selected engine and cycle, the sum of its saved sensor
contributions, the contribution from added constants, the internal score and
the prediction in cycles. It updates with the slider. The distinction between
explaining a calculation and diagnosing engine damage stays visible even when
the detailed section is closed.

**A walk explanation shows only the GNN-LRP paper's own views**, since
2026-10-01: the Engine tab, whose numbers are the walks added up by their
starting sensor, which that paper says is how its method gives sensor-level
explanations; **Score breakdown**, the score split into its parts; the
connections, the walks added up per connection, which that paper also allows;
**Largest walks**; and **Explanation check**, the curves that paper uses to
test its own explanations (its Section 4.1, where it calls the procedure node
flipping), for the selected cycle or engine, with the area
under each curve averaged over every saved one. The second and the last were
named "Score parts" and "Authors' check" until 2026-11-14; the section
"What each tab of a walk explanation shows" below says why they changed. Views borrowed from the Shapley
explanation or from the main paper — the remaining-life chart drawn after the
main paper's Fig. 7, the sensors ranked by average size, the per-sensor panels
over time and the heat map across engines — are not offered for walks, and the
paragraph comparing walks with Shapley values was removed. The calculation
section names the rule's setting γ the explanation was made with; one made at
γ 0, before the authors' own setting became the default, says that it is their
simpler baseline, GNN-GI, and has no stored check.

**The rule's setting can be chosen**, since 2026-10-02. A walk explanation
divides each graph layer's numbers among the sensors that sent them, and γ
(gamma) is the number that decides how much extra weight a positive
contribution gets in that division before the layer's shares are rescaled back
to the total it computed. Negative shares shrink; the total stays the same,
and so does the prediction. `explain/README.md` works one node through it by
hand, under "The setting gamma: the authors' own". When walks are the method,
a row named "How walk shares are divided (γ)" appears under Method, with four
options. Each has a label, which the form shows, and a short name, which is
what the page sends to the server, what `scripts/explain.py --gamma` takes and
what a stored explanation's folder name carries:

| Option | Short name | γ at the three graph layers | Where it comes from |
|---|---|---|---|
| The authors' setting, the default | `authors` | 0, 1.5, 0 | the default of the method's published code, 3 falling to 0, with the first replaced by 0 (assumption A-29) |
| No extra weight | `gnn-gi` | 0, 0, 0 | the method's simpler baseline, which its authors call GNN-GI |
| Halving extra weight | `falling` | 0, 0.5, 0.25 | the halving the GNN-LRP paper uses for VGG-16 (its Section 5.3), started here at the second graph layer; the numbers for this network are ours |
| Equal extra weight after the first layer | `flat` | 0, 1, 1 | ours |

The last two are the settings that the log's walk measurements set beside the
authors' to see how far a ranking of connections moves with γ, in the text
under their table of stored runs (assumption A-29). Explaining the same
windows under two options shows a reader what that comparison measures, one
window at a time.

The page sends the short name, never numbers, and the server refuses any name
it does not list (`validate_explain` in `runs.py`). `scripts/explain.py` turns
the name into one γ per graph layer, and every name gives the first graph
layer 0: that layer receives rescaled readings, which are negative below their
training average, and the rule's derivation assumes the numbers entering a
layer never are (assumption A-29). The row's i gives this reason once, rather
than each option repeating it; of the options, only the authors' names the
first layer, because its label would otherwise claim the authors' 3 there.
For a network with another number of graph layers, halving goes on halving and
the equal option stays at 1.
`test_no_positive_gamma_reaches_the_first_graph_layer` in
`tests/test_playground.py` records every γ the rule is run with, at the one
place it is applied, under all four options, and finds the first always 0.
`test_a_gamma_at_the_first_layer_would_change_the_walks_of_that_network` shows
that on the network it uses, which hands the graph three numbers per sensor, a
3 at the first layer would move the walks, so the guard protects something
that matters there. With one number per sensor it would cancel.

The stored explanation records the short name (`gamma_setting` in its
`summary.json`) and its numbers (`gamma`). Only when the option is not the
authors' does the explanation's row in the tables of stored explanations and
its job's name in the queue add the option's label, and its folder name the
short name (`_gamma-falling`, for example); the calculation section then gives
its numbers, not its name again. One made with no extra weight, from the form
or with `--gamma gnn-gi`, says that setting was chosen when it was made and
has the stored check, unlike the γ 0 explanations from before 2026-10-01.
**Explanation check** always compares the authors' setting with their baseline;
an option that is neither is checked beside them, drawn in gold and named as
the form names it. Not in orange, because orange already means a negative
share in this view: the guide above the explanation and the legend of the
connections say so. Not in the accent blue either, because it sits close to
the baseline's blue-green. Gold means no sign anywhere here; it names what the
network adds in the Score breakdown tab, whose own first row says so. Measured as
the straight-line distance between two colours in the CIE Lab colour space,
which is built so that equal distances look roughly equally different, the
accent blue is 32 from the baseline's colour in light mode and 23 in dark;
gold is 78 and 83 from it, and 69 and 63 from the ink colour that draws the
authors' setting. Against the figure's background a gold line has a contrast of 4.9 to
1 in light mode and 9.2 in dark, above the 3 to 1 a drawn line needs
(`test_a_chosen_setting_s_check_is_drawn_in_a_colour_far_from_the_baseline`
recomputes all of these from the colours `assets/app.css` defines).

**Wording correction, 2026-10-02.** From the commit that made the authors'
setting the default (f1adb1e, 2026-10-02) until the setting became
selectable, the paragraph headed “The rule.” in the calculation section said
that a walk explanation counts positive contributions more heavily, as the
method's authors do. That was false for the explanations made at γ 0 between
2026-09-26 and 2026-09-28, which are still listed, and the sentence after it,
which named their setting, contradicted it. It was found on 2026-10-02 while
the setting was being made selectable, and confirmed by the review of that
change. The paragraph now says that γ decides how much more heavily positive
contributions count, and the sentence after it gives the setting used.

**Wording correction, 2026-09-27.** The previous introduction began “Each value”
without saying which values it meant, and mixed chart instructions with
calculation checks. The revised text points to the visible sensor labels and
introduces the internal score before describing how the explanation divides it.

For a walk explanation over the test engines, engine number is not drawn as a
horizontal sequence: it is an identifier, so a line or left-to-right pattern
would have no meaning. Instead, one row per part of the score shows every
engine, the middle half of their values and their median, the middle value after
ordering them, with the chosen engine ringed in every row. Until 2026-11-14 a
second chart beneath it, of bars each starting where the last one ended, built
one chosen engine's score from its parts; the sum described in the next
section replaced it and is drawn for one engine's cycles as well. These
are signed totals. A small bar can mean little travelled through the graph, or
that large positive and negative walks cancelled; the list of the largest
walks names that distinction separately.

**Label correction, 2026-09-28.** The author could not interpret “constants”,
“stays” and “moves”. These were internal column names presented as explanations.
The chart now says **model-added part**, **routes within one group** and
**routes between groups**. Its caption first tells the reader what comparison
the chart supports: which part has the largest net effect, which parts reinforce
one another and which cancel. The detailed definitions follow the chart, so
they remain available without delaying the first view of the data.
The model-added part comes from learned additions inside the network, also
called biases. The additions are fixed after training, but their contribution
can vary because different inputs make different calculations pass them on.
It is not a reference-engine prediction or a constant sensor channel.
The groups collect sensor positions with matching model connections, not
physical engine components. A route between groups leaves its starting group
at least once, even if it later returns. The saved numeric columns keep their
original names; only their presentation changes. The selected-engine chart
shows the saved addition and the resulting prediction, explicitly distinguishing
score units from cycles. The three names of this paragraph were replaced again
on 2026-11-14, as the next section records.

### What each tab of a walk explanation shows

Rebuilt on 2026-11-14, after the author wrote that the tabs then named "Score
parts", "Largest walks" and "Authors' check" were "very ambiguous as to what
they are actually representing". Three things were wrong, and all three were
about saying, not about the numbers, none of which changed:

- **A tab did not say what question it answers.** Each now opens with that
  question as its heading, "What is the score made of?", "Which walks carry
  the most?" and "Does the explanation agree with the network?", followed by
  one or two sentences on what is drawn. A walk is defined again in each tab
  that uses the word, as the route one sensor's reading takes through the
  network's graph layers, because a reader may open any tab first.
- **Two words stood for one thing, and three names stood for nothing a reader
  could picture.** The page said "walk" in one tab and "route" in another, and
  called the parts "model-added part", "routes within one group" and "routes
  between groups". It now says "walk" everywhere, and the parts are **Added by
  the network**, **Walks that stay in their group** and **Walks that cross to
  another group**. Where an explanation has no group, because no two sensors
  share exactly the same connections, the last two say "sensor" in place of
  "group". "Authors' check" did not say whose authors or a check of what; it
  is **Explanation check**, and its heading says the rest.
- **The explaining stood apart from the thing explained.** A caption above a
  chart, the chart, then five paragraphs of definitions in a narrow column
  under it. Each definition now stands in the row or the card of the thing it
  defines.

**Score breakdown.** The chosen cycle's or engine's score is written the way a
sum is written by hand: one row per part with its name, one sentence on what
it is, its number and a bar; a rule; and the score under it. Each bar starts
where the bar above it ended, joined to it by a dashed line, and the outlined
bar of the score ends where the last part's bar does, so that the parts add up
to the score is drawn and not only asserted
(`test_a_walk_explanation_s_tabs_draw_the_stored_numbers_and_say_what_they_are`
in `tests/test_playground.py` checks both on a stored explanation, and that
its three parts add up to its score). Every cycle or engine is drawn on one
scale, wide enough for every running total, so the bars compare as the slider
moves. Under the sum, one sentence gives the prediction that score becomes and
says that a higher score always gives a longer one, up to the ceiling of the
labels; the same test checks, on the stored numbers, that the prediction is
that ceiling times the score put through the network's last step, a curve
that rises from 0 to 1. Two notes follow: what a group is, with this
explanation's groups, and why what the network adds differs from one cycle to
the next. Under the sum, the same parts are drawn for every cycle of the
engine, as lines with the chosen cycle marked on each, or for every test
engine, as the rows of dots described above.

**Largest walks.** One row per walk in place of a table of names joined by
arrows. A walk is drawn as one chip per position under the headings "Starts
at", "After layer 1" and so on, so the positions line up down the list and a
reader sees at once where two walks part. A chip with several names is a group
of sensors the graph layers cannot tell apart. Each row says whether the walk
stays in its group or crosses to another, in the colours of those two parts of
the score, worked out from the walk's own positions the way
`crossing_relevance` in `explain/walks.py` does. Its average share is a solid
bar, blue above zero and orange below, drawn inside a pale bar for its average
size with signs ignored; a solid bar much shorter than its pale one is a walk
whose share is positive at some cycles and negative at others. Above the list
stands how far the walks cancel, as a number, since a list of the largest
walks read without it suggests effects that are not there. The list is an
average over every saved cycle or engine, and says so, because the slider
above the tabs does not change it. "Show on engine" opens the Engine tab with
that walk chosen in its picker.

**Explanation check.** The two tests stand side by side where the panel is at
least 1180 pixels wide, each in its own frame with its name, which way is
better, and two sentences on what is done. The curves' legend is a table that
also gives each curve's number at the chosen cycle and its mean and spread
over all of them, with the mean and spread drawn on one scale beside the
numbers, so a reader sees how far the rankings overlap before reading that one
is ahead. The rankings are named for what they rank by: **Whole walks** value
a set of sensors by every walk lying wholly inside it, **Sensor totals** by
its sensors' own numbers added up, and each name ends with the setting of the
rule. The row of this explanation's own ranking is marked, and the order in
which that ranking took the sensors at the chosen cycle is listed under each
chart. **A defect was found and fixed here.** Until 2026-11-14 the curves did
not follow the slider: they stayed on the cycle or engine that was chosen when
the explanation was last drawn, while their caption said "the selected
window". They are now drawn again whenever the selection moves.

**Connections**, the tab only an explanation of the test engines has, held
nothing but a closed disclosure. Its picture is now drawn open under its own
heading, which says that it is an average and that the slider does not change
it.

### Locating the explanations on an engine

The Data documentation calls `ThesisEngineView.mountGuide`, which uses the
same cutaway and variable-location catalogue as Explain predictions. It shows
no invented explanation values. Selecting a marker identifies the component
and explains the measurement; Enter and Space provide the same action.

On the Data page, and only there, the parts that turn on one shaft share a
colour: blue for the fan, the low-pressure compressor and the low-pressure
turbine, orange for the high-pressure compressor and the high-pressure
turbine. A key on the drawing names the two colours and the speed the files
record for each shaft, `Nf` and `Nc`. Which parts share a shaft is this
project's reading of the colours in NASA's own diagram of the engine,
recorded on the C-MAPSS page under "The engine and its flow path". Under
Explain predictions the engine stays grey, because there blue and orange
already mean a positive and a negative share. As drawn, each colour is 84
parts in 100 of the website's blue or orange over the figure's background. In
the light theme they stand out from that background by 4.3 and 3.4 to 1, and
in the dark theme by 5.7 and 5.5, where a drawn shape needs 3 to 1;
`tests/test_docsite.py` computes the four.

### Help cards and the separate worked example

Settings and diagram steps with the same title use the same `sectionHelp`
function: the explanation, source note and tutorial link are identical. For
example, both **Rescale each sensor** cards explain the mean-and-spread and
training-range choices. The selected choice remains visible under the diagram
title. The tutorial addresses come from the same operation-name catalogue, so
sharing a card cannot replace its named tutorial with a general settings page.
Related titles share the explanation too: **Graph layer 1**, **Graph layer 2**
and **Graph layer 3** use the **Graph layers** help, while each links to its own
tutorial section. Their selected widths and input/output dimensions remain on
the diagram. The fixed temporal operations (last reading, average, three
summaries or every cycle) share the corresponding option's explanation and
tutorial link. Matching depends on the setting an operation controls as well
as its title, so a singular name or an alternative temporal stage does not
silently fall back to a second version of the text. Data operations without a
settings counterpart keep their own explanation in the same card layout.
Clicking a section heading opens its diagram operation; clicking that operation
returns to the matching setting. Help cards explain the operation once, cite
its source and link to the relevant reading. They do not repeat the diagram
as an input, operation and output table. The longer calculation sequence lives
at `docs/learn/08_worked_examples.md`, reached through **Follow one real
example** in the menu.

`worked_example.py` recomputes one training-engine window through one saved
network. Its displayed run name identifies the producing commit and timestamp;
the selected seed is named too. It never substitutes generated data or an
untrained network when that run is unavailable. This illustrates arithmetic,
not a single-seed accuracy claim. Tests compare the separated operations with
the model's normal prediction. The raw and capped RUL curves use recorded
cycles starting at one and one common vertical scale; the old dashed line
incorrectly started at the ceiling and was not an uncapped curve.

### The explanation overlay

Explain predictions opens with an engine cutaway drawn by `engine-view.js`.
Its layout follows the engine modules in Figures 1 and 2 of
[NASA's dataset paper](../../../../docs/references/saxena_2008_damage_propagation_modeling.pdf).
The same paper's Table 2 gives the variables' meanings. The section anchors
are documented; exact probe positions, blade counts, dimensions and detailed
cooling routes are not. Our drawing choices are recorded as the engine-overlay
assumption (A-31). NASA's
[EngineSim interactive](https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/enginesimu/)
provided a precedent for selecting a component on a cutaway; its code and artwork
are not embedded in this page.

**How the engine is drawn.** The drawing is 1,160 units wide and 688 tall, and
the engine's centre line runs across it at a height of 330. Each outline is
written once in `engine-view.js`, as pairs of a place along the engine and a
distance from that centre line. `both` draws it above the line and below it,
and `above` and `below` draw one side only. The core's shaft, for one, is
written `"M648,11 L800,11 L800,19 L648,19 Z"`. That becomes a strip from 648
to 800 at heights 311 to 319, which is 330 less 19 and 330 less 11, and its
twin at heights 341 to 349. Together they are a sleeve 11 to 19 units out from
the centre line. Inside it runs the fan's shaft, a bar 5 units either side of
the line, from 326 to 954. Because nothing is drawn by hand on one side only,
the two halves of the engine cannot differ. The arrangement is that of NASA's
simplified diagram of the engine. The proportions are not: the fan is 0.31 of
the engine's length across, against 0.50 in NASA's diagram, because fourteen
markers need the room above and below. The engine-overlay assumption (A-31)
gives both, with how they were measured and what was wrong with the drawing
before 2026-11-15. Under the engine a row of brackets, `RAIL`, marks where
each part that the core's air passes begins and ends. Each part's name stands
below its bracket, so no name covers the part it names.

**What is drawn over what.** The overlay draws the engine first, then the
model's connections, then the names of the parts, then each sensor's dashed
leader and its marker. A connection can therefore pass behind a name or a
marker, never over one. The markers stand where no connection of the paper's
graph passes behind a marker it does not end on: `tests/test_examples.py`
tests all 41 connections against all fourteen markers, counting a line as
hidden when it comes within 3 units of a marker's outline. Before 2026-11-15
six were hidden. The line from T30's marker to T50's, for one, ran behind the
box of phi; it now passes 33.9 units above that box. The same test checks
that no connection passes through a number. On the engine a marker's number
stands on its outer side: above a marker that is above the engine, below one
that is below it. Before 2026-11-15 every number was below its marker, and 20
lines ran through one, 19 of them through the number of a marker they end
on, because a line that leaves a marker above the engine for one below it
leaves downwards. On the graph layout the numbers stay below their markers.

When a sensor is selected or a saved walk is chosen, every other marker turns
quiet: its rim, its tint and its words fade to 38 parts in 100 of their
strength, and its base stays solid. Before 2026-11-15 the whole marker, its
base included, was faded to 38 parts in 100, so the lines drawn under it
showed through it: with T30 selected, each of its eight connections ran
through the name of the marker it ends on. Found by looking at the picture of
T30 selected.

The engine panel answers two different questions. Dashed leaders answer
"where does this variable belong?"; graph connections answer "which other
variables can it exchange information with in this model?" The two types of
line must never be read as the same relationship. Circles locate temperature
and pressure measurement regions. Rounded boxes identify shaft quantities,
calculated quantities such as corrected speed, and system quantities such as
cooling flow. Selecting a marker explains that distinction and highlights its
component and graph neighbours; selecting it again, or pressing Escape, lets
it go. The model's connections are always drawn. Until 2026-11-14 a tick box
could hide them and a button cleared the selection; the author had both
removed, along with the separate "Sensor graph" tab, which drew the same
graph coloured by rank as the paper's Fig. 9 (right) does. The engine panel's
graph layout colours each sensor by the sign and size of its value instead. Keyboard users can select markers with Enter
or Space. The surrounding chart keeps the page's full width, but the drawing
itself stops at 1,000 pixels and stays centred so the selected sensor's
explanation remains close below it. A narrow screen scrolls the drawing
horizontally while the controls and explanation wrap to the available width.
The drawing never shrinks below 820 pixels, where the parts' names, written at
16 units, are still 11 pixels tall. That is also the least any figure on a
documentation page takes, so on the Data page the engine fits wherever the
other figures fit. Until 2026-11-15 its least was 860, and 38 pixels of it
were out of sight there, in a box 822 wide.

**The engine in three dimensions.** A button named 3D stands at the right end
of the panel's controls while the engine cutaway is the chosen layout; the
graph layout has no engine to turn and no such button. Chosen, it replaces the
flat drawing by a solid model of the same engine, which the reader can turn.
The author asked for it on 2026-11-15. `engine-3d.js` makes the model from the
flat drawing's own outlines, the table `machine` in `engine-view.js`, so the
two cannot disagree about where a part begins or ends. Every outline is turned
about the centre line, the way a lathe turns a profile into a round body. The
core's shaft shows it with numbers. Its outline is the strip 11 to 19 units
from the centre line, between 648 and 800 along the engine. In the model every
corner of that part lies 11 or 19 units from the centre line, at 648 or at
800, which is a tube.

What is whole and what is cut is this project's choice (assumption A-31). The
parts that turn with a shaft are whole: the fan, the two compressors, the
core's shaft and the two turbines. The parts that stand still are cut along
the plane of the flat drawing. They are the two casings, which are the outer
shell round the fan, ending over the combustor, and the shell round the core;
the combustor; and the cone behind the last turbine. They keep the half behind
that plane, and a flat face closes them there, which is the flat drawing's own
outline. So what the model shows in that plane is the flat drawing, with the
parts that turn standing out of it whole. Where the flat drawing has one
four-cornered shape for a row of blades, the model has separate thin blades:
20 on the fan and 18 to 22 in each of the other 17 rows, 356 in all. Blades
that do not turn, the vanes, stand beside those rows at 15 places; each place
has 13 thin plates, set round the half of the ring behind the plane. How many
there are and how far each is twisted were chosen for how the picture reads.
They are not counts or angles of the engine, which no source this project
holds gives.

**Where a point of the model lands in the picture.** A view is two angles: a
turn, which is how far the intake is turned towards the reader, and a lean,
which is how far the top leans towards the reader when the engine is seen from
the side. The lean has two parts. Eight degrees of it are the reader looking
down on the engine, which never changes, so that a ring shows as an ellipse
and not as a line. What the lean has beyond those 8 degrees rolls the engine
about its own centre line, before it is turned. The model opens turned by 32
degrees with a lean of 8, so the engine is not rolled at all and the 8 degrees
are the look down. From the side with a lean of 0 the engine is rolled 8
degrees the other way, the look down undoes exactly that, and the view is the
flat drawing. Nothing gets smaller with distance, so a length in the model is
the same length in the flat drawing's units wherever it lies.

Nf's leader shows the arithmetic. In the flat drawing it ends at (310, 340),
which is 10 units below the centre line at 330. That is inside the fan's hub,
which reaches 34 units from the centre line there. The hub is whole in the
model and would hide that point, so the point is brought straight towards the
reader onto the hub's surface, by the square root of 34² − 10², which is 32.5
units. In the first view it lands at

```
across = 599 + 0.8480 × (310 − 599) + 0.5299 × 32.5
       = 599 − 245.1 + 17.2                           = 371.1
down   = 330 − (0.0738 × (310 − 599) + 0.9903 × (−10) − 0.1180 × 32.5)
       = 330 − (−21.328 − 9.903 − 3.835)              = 365.1
```

Here 599 is the place the model turns about, half-way between the front lip of
the outer casing at 92 and the tip of the cone at 1,106, and 330 the height of
the centre line. The multipliers are what a turn by 32 degrees and a look down
by 8 come to, with no roll. 0.8480 and 0.5299 are the cosine and the sine of
32 degrees, and 0.9903 is the cosine of 8 degrees. The sine of 8 degrees is
0.1392: times 0.5299 it gives 0.0738, and times 0.8480 it gives 0.1180. With
the multipliers rounded to the four digits printed, the three terms of the
second line add up to −35.066, and 330 less that is 365.066; with all their
digits the code gets 365.052. Both are 365.1, which is what the page writes.
It draws the leader from the marker at (268, 580), which has not moved, to
(371.1, 365.1). `tests/test_examples.py` does this arithmetic and holds both
numbers. Three of the fourteen leaders are brought forward this way, those of
Nf, NRf and Nc, the three that end on a shaft. Nc's ends 15 units below the
centre line on a shaft 19 units in radius, so it comes forward by the square
root of 19² − 15², 11.7 units. The other eleven end in the plane of the flat
drawing, where they did.

From the side, no part stands between any of the fourteen ends and the reader.
In a turned view a part that is whole can. In the first view that is so for
three ends: the high-pressure compressor stands 19.1 and 15.2 units in front
of those of Ps30 and Nc, and the fan 41.1 units in front of BPR's. The dot is
drawn all the same, and then appears to lie on the part in front of it.
`tests/test_examples.py` finds these three by testing, for each end, whether
the straight line from it to the reader meets a surface of the model.

**What turns and what stays.** The fourteen markers, their numbers and the
lines between them stay exactly where the flat drawing has them. A reader who
has learned where T30 stands finds it there, and the graph's lines do not
change with the view; a test compares the markers of the two pictures and
finds them equal. Only the end of each leader moves, with its dot, to where
the point it locates lies in the turned model. The brackets and the names
under the engine and the words on the flows lie in the plane the engine is cut
along and turn with it.

The names show while the engine is seen about as the flat drawing or the first
view shows it. They are at full strength for a turn between −9 and 33 degrees
and a lean between −15 and 34, and gone from a turn of −14 or of 36 and from a
lean of −20 or of 39 outwards; in between they fade. Each of the four outer
numbers is the last whole degree before something goes wrong. Turned to −14.76
degrees with a lean of 0, the last line of "Low-pressure turbine" runs under
the W31 marker, which does not move. Turned to 36.72 with a lean of 39,
"Combustor" and the "pressure" beside it overlap. Leaned to −20.02 with a turn
of −7, or to 39.24 with a turn of 20, a bracket lies on the engine. Those were
found by working out where every name and bracket lands in a view, with the
widths of the words as the browser Chromium draws them in the font Inter, and
counting two things as touching once they overlap by more than 1.2 of the
drawing's units. Of the 29,160 views a whole number of degrees apart, 360
turns by 81 leans, the names show in 2,842, and of the views a tenth of a
degree apart in 293,911. In none of either did a name or a bracket touch a
marker, another name or the engine. `tests/test_examples.py` holds those
limits of turn and lean and those counts of views. The four angles, and the
finding that nothing touches, come from one run on 2026-11-15 of scripts that
are not part of this repository, so they cannot be recomputed from it.

The markers belong to the plane of the cut too. How squarely it faces the
reader is one number: 1 from the side, 0 when the plane is seen edge-on, below
0 from behind, and 0.84 in the first view. The markers, their leaders and the
graph's lines fade as that number falls from 0.55 to 0.30, which with the
first view's lean is at a turn of 56 to 72 degrees. From the front and from
behind the engine is shown alone.

**How it is turned.** Dragging turns it, by 0.4 degrees for each pixel
sideways and by 0.25 for each pixel up or down: all the way round sideways,
and up or down as far as a lean of 40 degrees either way, which from the first
view's lean of 8 is 32 degrees one way and 48 the other. The arrow keys turn
it by 10 and by 6 degrees while the picture, or a marker on it, holds the
keyboard; the up key leans the top towards the reader, as a drag downwards
does. Home, or a double click, returns it to its first view. The 3D chart of
the values is turned the same way, by the same steps. Chosen with the button,
the model starts side-on, where it coincides with the flat drawing, and turns
to its first view in 0.65 seconds; a reader whose computer asks for less
motion gets the first view at once. The choice is kept while the page stays
open, so the next explanation opens the same way. On a touch screen an
up-and-down drag is left to the browser, which scrolls the page with it, so a
finger turns the model with a drag that starts sideways. The picture is never
narrower than the flat drawing's 820 pixels. On a screen narrower than that it
scrolls sideways, and a finger then scrolls it and does not turn it.

**How it is drawn.** The model is 31,685 corners joined into 43,674 triangles,
built once when 3D is first chosen. It is drawn with WebGL, the part of a
browser that hands triangles to the computer's graphics card; no library is
loaded. Each picture is drawn in three steps. First the colours: a surface
turned away from a light above the reader's left shoulder is drawn darker, and
the pale fill of the bypass duct, the room between the two casings, is laid
over them at a tenth of its strength, as in the flat drawing, so what lies
behind it still shows. Then the outlines, as the flat drawing has them. For
these the model is drawn a second time into a picture the reader never sees,
which records for every pixel which way the surface there faces and how far
away it is. A line is drawn wherever either of the two changes abruptly from
one pixel to the next, which is where one body ends in front of another, or
where a surface folds sharply. Last comes the flat drawing's line work, the
arrows of the air, the pipes and the flame, in the plane of the cut and hidden
by whatever stands in front of it; it is left out once that plane is turned
away from the reader. The colours are the flat drawing's and follow the page's
theme. A model whose tab is not the chosen one has no room to be drawn in. It
is drawn when its tab is chosen, and again whenever the room it is given
changes size. A browser that cannot draw the model keeps the flat drawing and
says so in one line.

**The question mark.** Until 2026-11-15 four notes and three links stood under
the drawing. The author asked for them to go from there, or to stand behind a
"?". They now open from a question mark at the right end of the controls,
beside the 3D button: what a marker's strength means and the largest value it
is scaled to, what the lines mean, what circles and rounded boxes stand for,
that the placement is schematic and that a strong share does not locate a
fault, and the links to NASA's two sources and to the engine-overlay
assumption (A-31). Over the 3D engine a fifth note says how to turn it, and
that a finger scrolls the picture where it is wider than the screen. The card
opens while the pointer or the keyboard is on the question mark, and stays
open once it is chosen, like the page's other information cards. Escape closes
it. Under the drawing the meaning of the two colours is left, what is said
about a marker or a saved walk once one is chosen, and one line each when the
browser cannot draw the model or the saved graph could not be read.

The engine and graph views show the same stored values, with the same colour
and width scales. Positive shares are blue and negative shares orange; the
strongest absolute value across all explained windows sets the marker scale.
The chosen cycle changes with the shared control above the chart tabs. For test
scope, this picks one test engine's last window; the separate average-connection view has
its own tab, Connections. No model is retrained or sensor data generated to draw it.

For graph walks, connection columns decide which edges exist, even when their
shares are zero; both directions are added before setting a line's width.
The total is over all graph layers, and opposing shares can cancel. For
Shapley and occlusion, `_explanation_edges` reads the selected seed's saved
matrix of connections, with `weights_only=True`; if the file or PyTorch is
unavailable, the panel says why it shows no connections. It never substitutes
the paper's graph for a correlation graph. Equal line widths for these methods
describe connectivity only, not importance.

The saved-walk selector shows one position per graph layer. A slash denotes
a group whose members the model cannot distinguish. All compatible connections
are highlighted; choosing one group member would invent a distinction missing
from the saved result. The walk's displayed share is its saved average across
all explained windows, explicitly separate from the chosen window's node and
connection values. Repeated groups remain visible in the layer sequence even
when the drawing would place them on top of themselves. A strong share is an
explanation of this model's prediction, not a diagnosis of the component.

The real stored examples in `tests/test_examples.py` exercise both layouts,
signed values, fixed scales, zero-share connections and grouped walk paths.
The saved-matrix example in `tests/test_examples_torch.py` checks that a
correlation graph comes from the selected network rather than the paper.

**Beside the paper's Fig. 10.** For an engine explained with Shapley values,
the page redraws the paper's Fig. 10 from the numbers of its Table 12, above
the stored engine at the same graph numbers, where graph `g` is the engine's
`g`-th window, ending at its cycle `g` + 29 (our reading; the paper never says
which cycle a graph is, assumption A-35), and counts **how often a sensor joins the red four**, the four
largest values, from one graph to the next. Within the three stages there are
12 such steps. At graph 190 of Table 12 the four largest are Nc 2.37, Ps30
2.29, BPR 1.84 and T50 1.65, with phi fifth at 1.59. At graph 191 BPR has
fallen to 1.18 and the four largest are Ps30 4.23, Nc 2.60, phi 1.51 and T50
1.42. So phi joins the red four there, once, and in the other eleven steps
nothing joins. The page counts the stored engine the same way, and, when every
window was explained, over all of that engine's steps as well. A large count
means the sensors this network leans on move from one window to the next, which
is not something the paper's table shows. Each stage's rings stand five to a
row at no less than 150 pixels each, so the names inside them stay readable;
where a stage is narrower, on a phone, it scrolls sideways, with its heading
staying in view, and in the first stage the names of its two rows, the
paper's and this engine's. Every name in the rings and on the sensor graph is
drawn after all the circles, so no circle covers one, and resting the pointer
on a name shows the same words as its circle. The sensor graph never shrinks
below 540 pixels, where its names are 8.6: on a phone it scrolls sideways
instead of falling to 4. In the ranked row above it, each circle is 50
pixels across, room for the longest name, htBleed, at 11.

---

## Things that will catch you out

**A test that swaps out a function has to swap it in the file that calls it.**
A test can replace a function for as long as the test runs; pytest's
`monkeypatch.setattr(place, "name", replacement)` does that by rebinding
`name` in `place`. A Python function looks up the names it uses in the file
where it was defined, never in `__init__.py`. `stage_detail` is defined in
`design.py` and calls `_files_present` there, so the test that makes it behave
as though the NASA files were missing replaces `design._files_present`
(`tests/test_examples.py`). That is also why `__init__.py` does not offer
`_files_present`: if it did, replacing `playground._files_present` would rebind
a second name for the same function, one that nothing reads, and the test
would quietly use the real files. Checked on a two-file copy of this layout
when the file was split, replacing the name in each place in turn:

```
patched the package : read the files
patched the module  : show the download link
```

**A run with one seed keeps its blank standard deviation blank.** The stored
summary files write `null` there, because one run has no spread. It would be
easy to turn that into a `0.0` on the way through, and it would be a lie: it
would read as "measured, and it was zero" instead of "not measured". The page
prints no spread at all.

**A job is marked running a moment before its process exists.** The queue
takes the next job, marks it running, and only then asks the operating system to
start the command. Until 2026-09-14 a Stop that arrived in that moment found no
process to end, did nothing, and the job ran to completion while the page
waited for it to stop. It was first written up as a Windows problem — that
ending a process there does not reach its children — and that diagnosis was
wrong: checked directly, the process did not yet exist when Stop arrived, and
once it did exist it ended in a tenth of a second. Now starting the process and
checking for a Stop happen under the same lock, so a Stop is either seen before
the process starts, which then never starts, or finds the process and ends it.
`tests/test_playground.py` covers the first case.

---

## What each name means

### `validate_settings(payload)` and `paper_row_for(subset, temporal, graph, spatial)`

The first takes the settings the page sent, a dictionary, and returns every
setting checked against its range and filled from its default; an unknown
setting or a value out of range raises a `SettingsError`, whose message is what
the page shows. The second returns the row of the paper's results those
settings may be set beside, as a dictionary of its four measures, or `None`
together with the reason there is none. `spatial` is `"gcn"` for a network with
graph layers, `"none"` for one without, and `"rgcn"` for one with labelled
graph layers, for which no row applies; left out or `None`, as a run stored
before the choice existed gives it, it means `"gcn"`. `validate_settings`
refuses `"rgcn"` with any sensor graph but the paper's and Zhou et al.'s.

### `JobManager(root)`

The queue of the playground's commands for one project directory. Its
`submit_training(settings)` and `submit_explanation(request)` add a job and
return it, named by `job_label` or `explanation_label`; `cancel` removes a
queued job or ends a running one, `forget` removes ended jobs and deletes their
folders, and `snapshot` returns every job with its progress — this server's and
those read back from earlier servers' folders by `job_history` — for the page to
draw.

### `list_runs(root)`, `run_detail(root, name)` and `compare_runs(root, first, second)`

Every finished run anywhere below `reports/`, newest first, each with the
published row it may be set beside and the cautions that apply.  An ordinary
run is named by its folder; a run grouped inside a sensitivity study is named
by its whole path below `reports/`, such as
`sensitivity_.../runs/FD001/reference`, so two sub-datasets' `reference`
folders remain distinct.  The other two functions return one run in full,
with every seed's per-pass record and test predictions and every stored
explanation, or two runs paired seed by seed, with the settings that differ
and a paired *t* and *p* for each measure.

Each listed run also carries `parameters`, every setting it recorded, on one
level, which is what the run list's "More filters" reads. The names are the
ones `compare_runs` uses for a setting that differs: `preprocessing.` before
a key of the run's `preprocessing_config.yaml` (`preprocessing.window_size`),
`model.` before a key of the network's description in `summary.json`
(`model.gcn_hidden`), `training.` before a key of the training settings
(`training.learning_rate`), and `seeds`, `split`, `commit`, `early_stopping`
and `reported_weights` for what only the run's record holds. Four details:

- The training settings are read from each seed's `training_config.yaml`,
  which holds more than the summary does: the device, the update rule, the
  loss. A value all seeds agree on stands once. Where they disagree, the value
  is a list with one entry per seed, in the order of the seed numbers, and a
  seed that did not record the setting contributes the words `not recorded`.
  A seed with no such file is read from the summary's `training`.
- The free-text `notes` are left out, and so is the training `seed`, which
  differs between the seeds of one run by design.
- A key with the value `None` is kept. It says the setting was written down
  and left empty, which is different from a key that is absent.
- Two values are readings, not copies, and are the ones the list's columns
  already show: `split` is `none` for a run that held no engine back whatever
  its record says, and `model.spatial` is `gcn` for a run stored before the
  graph layers could be left out, which recorded no choice and had them.

A seed's file is parsed once and kept, under its path, its time of change
and its size, so a list of 139 runs does not parse several hundred files
again on every request, while a file that is rewritten is read again. Measured
on those 139 runs on 2026-11-14, on the machine this was built on: 0.39
seconds for the first list after the server starts, and between 0.13 and 0.14
seconds for each of the five after it.
