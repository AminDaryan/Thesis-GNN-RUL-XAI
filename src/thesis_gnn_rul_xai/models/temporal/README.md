# `models/temporal` — what each sensor node ends up carrying

A window of thirty flight cycles goes in, per sensor. One or more numbers come
out, per sensor. That is the whole job of this folder.

```
(batch, 14 sensors, 30 cycles)  ->  a temporal stage  ->  (batch, 14 sensors, k)
```

The graph layers that follow never see a cycle. They see whatever this stage
leaves them, and `k` — the width of the first graph weight matrix `W(1)` — is
read off **the stage**, never off the data.

---

## Why this folder exists at all

Until this stage was written, the reduction happened one line before the
pipeline returned:

```python
windows = np.transpose(windows, (0, 2, 1))   # (n, 14, 30)
windows = windows[:, :, -1:]                 # (n, 14, 1) -- 29 cycles discarded
```

and the model took its width from the array it was handed:

```python
ESTGNN(adjacency, in_features=prepared.train.features.shape[2])
```

Two things were wrong with that, and the second one cost the project real work.

**It put a decision about the model inside the data.** Whether a sensor node
carries the last cycle, the average of the window, or something a small network
computed is a question about the architecture. It was being answered in
`data/windowing/`, where it looked like a property of the dataset.

**It left a path from a preprocessing setting to the shape of the network.**
Delete that slice and `W(1)` silently becomes `(30, 32)` instead of `(1, 32)`.
That is what happened on 2026-08-28: 30 raw cycles reached the first graph
layer, the model scored *better*, and two of the project's three configuration
comparisons reversed direction before anyone noticed the architecture had
changed. The full story is in `docs/assumptions/A-07.md` (assumption A-07).

With the stage in place there is no such path. The pipeline always hands over
every cycle, the stage says what happens to them, and the network's shape
follows from the stage.

---

## The stages

| Name | What a node ends up carrying | Learns? | `out_features` |
|---|---|---|---|
| `last_cycle` | the most recent reading of the window | no | 1 |
| `mean_window` | the average of the window | no | 1 |
| `window_summary` | the last reading, the average, and the change across the window | no | 3 |
| `raw_window` | every cycle, untouched | no | 30 |
| `lstm` | what a recurrent network read out of the window | yes | 1 by default |
| `gru` | the same, with a simpler recurrent cell, which the paper does not have (assumption A-36) | yes | 1 by default |
| `tcn` | what short lists of multipliers, slid along the cycles in several stacked steps, read out of the window (a temporal convolutional network, explained below), which the paper does not have (assumption A-43) | yes | 1 by default |

`last_cycle` is the default and is what every result in this project before
2026-09-09 was produced with. It is this project's choice (assumption A-07):
Table 4 of the paper prints one number per sensor entering the first graph
layer, that number comes out of a recurrent stage in the paper, and when that
stage is not used the latest reading stands in for it.

### `lstm` — what the paper actually describes

Wen et al. say it four times on page 4, three of them in Section 2.2:

> "Each sensor s ∈ {1, 2, …, n} is associated with a **dedicated** LSTM network"

with Equation 7 indexing the hidden state by sensor, and each sensor's readings
processed "independently" through "separate specialized pathways". The fourth
is in the introduction to Section 2, above Section 2.1, whose list of the
design's strengths opens with "Independent parallel LSTM networks for each
sensor". Until 2026-11-15 this page put all four in Section 2.2; checking the
text of page 4 for the TCN's assumption entry (A-43) found the fourth above it.

So `LSTMStage` builds **fourteen** recurrent networks, one per sensor, each
reading that sensor's thirty cycles. This is a **citation, not a choice**:
`shared_across_sensors=True` exists as a cheaper alternative, and any number
produced with it has to say so.

What the paper does *not* say is narrower than "the LSTM is unspecified". Table
4 has no recurrent row at all — it begins at the node features — and Table 6
lists the learning rate, 200 epochs, batch size 32, thirty time steps, Adam and
MSE loss. There is no hidden size, no depth, and no projection. Those three are
this project's choices (assumption A-26).

Nor does the paper give the numbers the stage starts from before training. The
stage sets none, so PyTorch's own apply: every multiplier and offset in a cell
is drawn evenly from −1/√32 to +1/√32, about ±0.177. That starts each cell's
forget gate, the part that decides how much of the cell's memory is kept from
one cycle to the next, near one half; Gers et al. (2000), who added that gate
to the LSTM, start theirs above one half (assumption A-34).

### `tcn` — a convolutional stage the paper does not have

**Why it is here.** The paper's stage reads each sensor's thirty cycles with a
recurrent network: one reading at a time, oldest first, carrying a memory from
cycle to cycle. Every explanation in this project is an explanation of a
network with *some* temporal stage in front of the graph. Whether the
predictions, and what the explanation methods say about them, depend on that
particular way of reading time is a question the recurrent stages alone cannot
answer, because the GRU (assumption A-36) reads time the same way the LSTM
does. A temporal convolutional network (TCN) reads it differently: through
short lists of multipliers slid along the readings (filters, explained below),
with no memory carried from cycle to cycle. Swapping it in, and changing
nothing else, is a controlled comparison of the temporal stage.

It is **not** the paper's network. Section 2.2 builds the temporal stage from
"parallel LSTM networks" only. The row "TCN [53]" in the paper's Table 8 (page
10, a root mean squared error, RMSE, of 18.01 cycles on FD001) is a different
published network, Liu et al.'s SAE-TCN (the paper's reference 53), set beside
ESTGNN for comparison; it is not ESTGNN with a TCN in front of the graph. So no
published row applies to a run of this stage. The design follows Bai, Kolter
and Koltun (2018), "An Empirical Evaluation of Generic Convolutional and
Recurrent Networks for Sequence Modeling", arXiv:1803.01271v2; every departure
from it is a choice this project made and recorded (assumption A-43).

#### One convolution along the cycles

A **convolution along the cycles** slides a short list of multipliers, the
filter, along a sensor's readings. At each cycle it multiplies a few readings
by the filter's multipliers, adds the products, and adds an offset. The number
of readings it multiplies is the **kernel size**, `k`. Two more words decide
*which* readings those are:

- **Causal**: only the current cycle and earlier ones, never a later one; Bai
  et al.'s Section 3.2 defines causal convolutions as those "where an output at
  time t is convolved only with elements from time t and earlier in the
  previous layer". That is not what keeps later cycles out here: a window ends
  at the cycle its label belongs to, so no later cycle reaches this stage
  whatever its filters do. It matters because the stage keeps only the number
  computed at the window's last cycle (see "One network per sensor" below): a
  causal filter reads backwards from there, into the window, where a filter
  centred on that cycle would spend half of what it reads on zeros put after
  cycle 30.
- **Dilation** `d`: the readings are `d` cycles apart. With `k = 2` and
  `d = 2` the filter at cycle 5 reads cycles 5 and 3.

Bai et al. write it as their Equation 2:

```
F(s) = Σ_{i=0}^{k-1}  f(i) · x_{s - d·i}
```

`x` is one sensor's readings in cycle order, `x_s` the reading at cycle `s`;
`f(0)` to `f(k-1)` are the filter's `k` multipliers; `d` is the dilation; and
`F(s)` is what the convolution hands on at cycle `s`. The index `s - d·i`
only ever looks back: `i = 0` is the current cycle and `i = k-1` the furthest
back, `(k-1)·d` cycles earlier. Where that would fall before the first cycle,
the reading is taken to be zero: the readings are **padded** with `(k-1)·d`
zeros on the earlier side only. Bai et al.'s Section 3.2 adds zero padding of
the kernel size minus one, so that each layer's output is as long as its input;
with a dilation `d` the same length takes `(k-1)·d` zeros, which is what each
convolution here adds.

**On real readings.** T24, the temperature at the outlet of the low-pressure
compressor, for the first four cycles of FD001 training engine 1, smoothed and
rescaled exactly as in the worked example at the end of this page:

```
x = [-1.987346, -1.603900, -1.179785, -0.967728]
```

A filter with `k = 2`, `d = 2`, multiplier 0.75 on the current cycle, 0.25 on
the cycle two back, and no offset. Two zeros are put in front, so cycles 1 and
2 have something "two cycles back" to read:

```
padded = [0, 0, -1.987346, -1.603900, -1.179785, -0.967728]

cycle 1:  0.75 × -1.987346 + 0.25 × 0           = -1.4905095
cycle 2:  0.75 × -1.603900 + 0.25 × 0           = -1.202925
cycle 3:  0.75 × -1.179785 + 0.25 × -1.987346   = -0.88483875 - 0.4968365 = -1.38167525
cycle 4:  0.75 × -0.967728 + 0.25 × -1.603900   = -0.725796 - 0.400975   = -1.126771
```

The products are exact for the six-decimal readings shown; the code works from
the unrounded readings and agrees to the four decimals PyTorch prints.

Four readings in, four numbers out, one per cycle, and the number at cycle 3
never saw cycle 4. The code does the same arithmetic. `_CausalConv` is the one
causal convolution the stage is built from; its multipliers are set by hand
here so the result can be checked against the lines above. The readings are
held in a PyTorch **tensor**, an array like a NumPy array that the network's
code works on; `x.shape` gives its length along each axis. `bias` is PyTorch's
name for the offset, and `with torch.no_grad():` lets the code overwrite the
multipliers in place without PyTorch recording that step as part of a
calculation it may later have to differentiate during training:

```python
import numpy as np
import torch
from thesis_gnn_rul_xai.config import PreprocessingConfig
from thesis_gnn_rul_xai.data.pipeline import run_preprocessing
from thesis_gnn_rul_xai.models.temporal import TCNStage, _CausalConv

four = run_preprocessing(PreprocessingConfig(seed=42, window_size=4))
# The paper keeps sensor(s) ['P15'], but in this data they carry no usable variation. ...
#                                (a warning the pipeline prints; P15 stays, as Table 3 has it)
row = int(np.flatnonzero(four.train.units == 1)[0])       # engine 1, cycles 1 to 4
names = list(four.sensor_symbols)
t24, t50 = names.index("T24"), names.index("T50")         # 0 and 2
x = torch.from_numpy(four.train.features[row:row + 1, t24:t24 + 1])
x.shape
# torch.Size([1, 1, 4])          one window, one sensor, four cycles

conv = _CausalConv(1, 1, kernel_size=2, dilation=2, groups=1)
with torch.no_grad():
    conv.conv.weight[:] = torch.tensor([[[0.25, 0.75]]])   # [two cycles back, current]
    conv.conv.bias.zero_()
    print(conv(x))
# tensor([[[-1.4905, -1.2029, -1.3817, -1.1268]]])
```

**Do not confuse PyTorch's order with Equation 2's.** `nn.Conv1d`, the
convolution PyTorch provides, stores the multiplier for the *earliest* reading
first: `weight[..., 0]` multiplies the cycle two back and `weight[..., 1]` the
current one, the reverse of `f(0)` and `f(1)`. The multipliers are learned, so
the order does not change what the stage can compute, only which stored number
is which; it matters when reading trained multipliers off a saved network.

#### A block, and the shortcut around it

The stage stacks **blocks**, each built after Bai et al.'s Figure 1(b) and
Section 3.4, without the weight normalisation and dropout they add (see "What
it learns, and what it leaves out" below): two causal convolutions with the
same dilation, each followed by ReLU (which replaces every negative number by
zero and keeps the rest), and then a **shortcut**: the block's input is added
to what the two convolutions produced, and ReLU is applied once more. Bai et
al.'s Equation 3 writes this as

```
o = Activation(x + F(x))
```

`x` is what enters the block: one sensor's readings for the first block, the
previous block's numbers for the others. `F(x)` is what the two convolutions,
each followed by ReLU, make of `x` (the letter `F` is reused from Equation 2,
where it stood for one convolution). `Activation` is ReLU, and `o` is what the
block hands on. Adding `x` means that a block whose convolutions hand on zeros
passes its input on as it came (after ReLU), so the convolutions only have to
learn how to change what the block receives.

On T24's four readings, one block that hands on one number per cycle, with
its multipliers set by hand: the first convolution takes −0.25 times the
previous cycle's reading and −0.75 times the current one (dilation 1, so one
zero is put in front), and the second passes its input on unchanged. Cycle 2:

```
first:   −0.25 × −1.987346 + −0.75 × −1.603900  =  0.4968365 + 1.202925  =  1.6997615
ReLU, then the second convolution, then ReLU:                              1.6997615   = F(x)
o:       ReLU(x + F(x))  =  ReLU(−1.603900 + 1.6997615)  =  ReLU(0.0958615)  =  0.0958615
```

At cycle 1 the first convolution gives −0.75 × −1.987346 = 1.4905095, and
`x + F(x)` = −1.987346 + 1.4905095 = −0.4968365, which the last ReLU turns
into 0. In the code (`_TCNBlock`, one block of the stage; with one number in
and one out the shortcut needs no conversion, as the next paragraph explains):

```python
from thesis_gnn_rul_xai.models.temporal import _TCNBlock

block = _TCNBlock(1, 1, kernel_size=2, dilation=1, groups=1)
with torch.no_grad():
    block.first.conv.weight[:] = torch.tensor([[[-0.25, -0.75]]])   # [previous, current]
    block.first.conv.bias.zero_()
    block.second.conv.weight[:] = torch.tensor([[[0.0, 1.0]]])      # hands its input on
    block.second.conv.bias.zero_()
    print(block(x))
# tensor([[[0.0000, 0.0959, 0.1060, 0.0530]]])
```

A convolution can hand on more than one number per cycle: `C` filters, each
with its own multipliers, give `C` numbers per cycle, called **channels**, and
a convolution in the next block reads all `C` of them at each of its `k`
cycles. `C` is set by `temporal_hidden`: 16 in the examples below, and 32 when
it is not given, the same default as the recurrent stages' hidden size (see
"What it learns, and what it leaves out" for which recurrent stage each width
is matched with). For a width of 2 or more, the first block's input has one
number per cycle and its output `C`, so the two cannot be added; there the
shortcut goes through a convolution of kernel size 1 (`C` multipliers and `C`
offsets, reading the current cycle only), which turns one number into `C`, as
Bai et al.'s Figure 1 caption describes ("An 1x1 convolution is added when
residual input and output have different dimensions"). Later blocks, and every
block at width 1, add their input unchanged.

**Do not confuse the two meanings of channel.** Wen et al. speak of
"individual sensor channels" (Section 2.2), meaning each sensor's sequence of
readings. Here a channel is one of
the `C` numbers a convolution hands on at each cycle; every sensor's network
has `C` of its own, so the stage as a whole has 14 × `C`.

**Do not confuse a convolution along the cycles with a graph convolution.** The
graph layers after this stage also use the word (`models/README.md`, "What a
graph convolution does"): there each sensor combines numbers from the sensors
it is connected to, all at one moment. Here each sensor combines its own
readings from neighbouring cycles, and no number crosses from one sensor to
another.

The blocks' dilations double: 1, 2, 4, 8. That is how a stack of short filters
reaches far back. Bai et al.'s Section 3.3 gives the "effective history of one
such layer" as `(k − 1)d` cycles: its output at cycle `t` reads back to cycle
`t − (k − 1)d`. Put a second convolution on top, and its output at cycle `t`
reads the first one's outputs back to `t − (k − 1)d`, each of which reads a
further `(k − 1)d` back, so the two histories add. Each block has two
convolutions with the block's dilation, and the `L` blocks' dilations are 1,
2, …, 2^(L−1), so the last output of `L` blocks sees its own cycle plus all of
those histories:

```
1 + 2(k − 1)(1 + 2 + … + 2^(L−1))  =  1 + 2(k − 1)(2^L − 1)   cycles
```

This count is called the stage's **reach** here (the literature's *receptive
field*: how many input cycles can influence one output). The default, `k = 2`
and `L = 4`:

```
1 + 2 × 1 × (1 + 2 + 4 + 8)  =  1 + 2 × 15  =  31 cycles  ≥  the 30-cycle window
```

With three blocks it would be `1 + 2 × 7 = 15`, and cycles 1 to 15 of every
window could not influence anything. That is checked on engine 1's real
thirty-cycle window, the same engine and seed as above with the usual window
length: add 1.0 to one of T24's thirty readings at a time, and ask whether
T24's output moved. The starting multipliers are random, so the random number
generator is fixed first to make the run repeatable (`torch.manual_seed`
prints nothing that matters here):

```python
thirty = run_preprocessing(PreprocessingConfig(seed=42))
row = int(np.flatnonzero(thirty.train.units == 1)[0])     # engine 1, cycles 1 to 30
window = torch.from_numpy(thirty.train.features[row:row + 1])
window.shape
# torch.Size([1, 14, 30])

for levels in (3, 4):
    torch.manual_seed(0)
    stage = TCNStage(window_size=30, n_nodes=14, channels=16, levels=levels)
    with torch.no_grad():
        before = stage(window)[0, t24, 0]
        moved = []
        for cycle in range(30):
            nudged = window.clone()
            nudged[0, t24, cycle] += 1.0
            if stage(nudged)[0, t24, 0] != before:
                moved.append(cycle + 1)
    print(levels, stage.receptive_field, moved[0], "to", moved[-1], len(moved))
# TCN stage sees only the last 15 of the 30 cycles in a window.   (a warning, for levels=3)
# 3 15 16 to 30 15      cycles 1 to 15 change T24's output by exactly 0.0
# 4 31 1 to 30 30       every cycle of the window can move it
```

The loop's first passes, for three blocks: cycle 1 is nudged and the output is
unchanged to the last digit, so 1 is not kept; the same for cycles 2 to 15;
cycle 16 changes it, so 16 is the first entry of `moved`.

The reach is a ceiling, not a promise: inside it a cycle can still have no
effect, when every path from it passes through a ReLU whose input is negative
for this window, so that the ReLU hands on 0 and a small change does not get
through. Outside it a cycle never has one. Because the reach, 31, is one cycle
longer than the window, one padded zero lies inside it: 31 positions, the 30
cycles and that zero.

Causality holds for every block's output at every cycle, not only the last.
Add 1.0 to T24's reading at cycle 20 and compare what the four blocks hand on,
all 224 channels at all 30 cycles:

```python
torch.manual_seed(0)
stage = TCNStage(window_size=30, n_nodes=14, channels=16)
with torch.no_grad():
    nudged = window.clone()
    nudged[0, t24, 19] += 1.0                          # cycle 20 of T24
    change = (stage.blocks(nudged) - stage.blocks(window))[0]
int((change[:, :19] != 0).sum())                       # entries at cycles 1 to 19 that moved
# 0
(change != 0).any(dim=0).nonzero().flatten().add(1).tolist()
# [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30]          the cycles at which something moved
(change != 0).any(dim=1).nonzero().flatten().tolist()
# [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]   the channels that moved: T24's own
``` In the first block a padded
zero is a reading of 0, which after the default rescaling means the training
engines' average and after rescaling to a fixed range means their minimum
(assumption A-03); in later blocks it is a channel value of 0.

#### One network per sensor, and the number each hands on

Section 2.2 gives each sensor its own LSTM, and this stage gives each sensor
its own TCN in the same way: fourteen sets of multipliers, none shared. They
run side by side as one **grouped convolution**, PyTorch's way of running
several independent convolutions in one call: with 14 groups, channels
`16·j` to `16·j + 15` are computed from sensor `j` alone, counting the sensors
from `j = 0`, T24 (so T24's are channels 0 to 15, as the last check showed).
On the real window:

```python
torch.manual_seed(0)              # prints PyTorch's random number generator; not shown
stage = TCNStage(window_size=30, n_nodes=14, channels=16)
with torch.no_grad():
    nudged = window.clone()
    nudged[0, t50, :] += 1.0                 # every one of T50's thirty readings
    change = (stage(nudged) - stage(window))[0, :, 0]
[name for name, c in zip(names, change.tolist()) if c != 0.0]
# ['T50']                        the other thirteen sensors' outputs change by exactly 0.0
```

That independence
is also what the exact Shapley values rely on when they run the stage once per
window rather than once per combination of sensors (`explain/README.md`, under
"Why the temporal stage runs only once per window").

From the last block the stage keeps only the output at the window's last cycle,
`C` numbers per sensor, and one linear layer shared by the fourteen sensors
turns those into the one number per sensor that Table 4 prints, as the LSTM
stage does with its last hidden state (assumption A-26). A linear layer is a
weighted sum plus an offset: here `C` multipliers and one offset, the same for
every sensor, which turn a sensor's `C` numbers into one. The shapes, for a
batch of `B` windows and `C = 16`:

```
(B, 14, 30)  →  4 blocks, 14 groups  →  (B, 224, 30)       224 = 14 sensors × 16 channels
             →  keep cycle 30        →  (B, 224)
             →  one row per sensor   →  (B, 14, 16)
             →  shared linear layer  →  (B, 14, 1)          what the graph layers receive
```

`shared_across_sensors=True` builds one TCN for all fourteen sensors instead,
as it does for the recurrent stages; that is not the paper's arrangement.

#### What it learns, and what it leaves out

A convolution with `out` filters, each reading `in` numbers per cycle at `k`
cycles, holds `out × in × k` multipliers and `out` offsets. So at kernel size 2
and four blocks, one sensor's network holds `14C² + 12C` numbers for a width
of 2 or more: the first block's two convolutions `3C` (`C × 1 × 2 + C`) and
`2C² + C` (`C × C × 2 + C`), its shortcut `2C` (`C × 1 × 1 + C`), and three
more blocks of two convolutions each, `3(4C² + 2C)`. At width 1 there is no
shortcut convolution, and it is `14C² + 10C`, 24 numbers. Fourteen networks
plus the shared projection's `C + 1`, measured on the real objects:

| Width `C` | TCN stage | Recurrent stage of matching size | Its size |
|---|---|---|---|
| 8 | 13,897 | `lstm`, hidden 16 | 17,041 |
| 16 | 52,881 | `lstm`, hidden 32 | 62,753 |
| 32 | 206,113 | `lstm`, hidden 64 | 240,193 |

Each TCN width is half the matching LSTM's hidden size, which makes the TCN of
a row 14 to 18 % smaller than the LSTM (13,897 / 17,041 = 0.816; 52,881 /
62,753 = 0.843; 206,113 / 240,193 = 0.858). A comparison between the two stages
of one row is therefore not won by the TCN having more numbers to learn. Left
at their defaults, the two stages are **not** a row of this table: both read
`temporal_hidden`, 32 unless given, so `--temporal tcn` alone builds the
206,113-number stage, whose partner is the LSTM at hidden 64, while
`--temporal lstm` alone builds the 62,753-number one. Setting a TCN beside the
default LSTM takes `--temporal-hidden 16`.

Bai et al.'s block also normalises each filter's multipliers and randomly
switches off whole channels during training (dropout). Neither is used here,
because no other stage in this project has either (assumption A-40), and the
starting multipliers are PyTorch's own, as for the recurrent stages
(assumption A-34). Those departures, and the kernel size and number of blocks,
are this project's choices (assumption A-43).

```python
stage.receptive_field
# 31
stage.blocks(window).shape       # what the four blocks hand on, every cycle kept
# torch.Size([1, 224, 30])
stage.blocks(window)[:, :, -1].reshape(1, 14, 16).shape   # cycle 30, one row per sensor
# torch.Size([1, 14, 16])
stage(window).shape              # the last cycle, through the shared linear layer
# torch.Size([1, 14, 1])         one number per sensor, from its own network
sum(p.numel() for p in stage.parameters())
# 52881
```

The numbers the stage hands on, like the LSTM stage's, depend on its random
starting multipliers and mean nothing until it has been trained, so only the
shapes are shown.

`tests/test_examples_torch.py` runs every number in this section on the real
FD001 files (`test_example_tcn_readme_on_real_windows`), the causality of every
block at every cycle included. `tests/test_models.py` checks the same
properties for other settings, on random numbers because they do not depend on
the readings, and one thing a 30-cycle window is too short to show: when every
multiplier and every reading is positive, so that no ReLU hands on 0, exactly
the formula's 31 cycles move the last output.

### `window_summary` — three numbers a person could read off a plot

Not in the paper (assumption A-28). For each sensor it hands on the last
reading, the average of the thirty, and the **change**: how far the best
straight line through the thirty readings rises from the first cycle to the
last.

That line is the one that makes the squared vertical distances from the points
smallest. With the cycles numbered from the middle of the window, so that
`t = −14.5, −13.5, …, +14.5` and those numbers add up to zero, its slope is

```
slope  = Σ t × reading  /  Σ t²          (Σ t² = 2247.5 for 30 cycles)
change = slope × 29
```

`t` is how many cycles a reading sits after the window's middle, `reading` is
the scaled value at that cycle, and the sum runs over all thirty. Numbering from
the middle is what lets the average drop out of the formula: moving every
reading up by the same amount adds that amount times `Σ t`, which is zero, so
the slope ignores where the series sits and measures only which way it goes.
The change is multiplied back up by 29, the number of cycles from the first
reading to the last, so it is in the readings' own units, like the other two.

On the real data, `T50` of engine 1 over its cycles 1 to 30 (after smoothing and
scaling) ends at −1.2938, averages −1.0449, and its line falls by 0.3598 across
the window: a slope of −0.012408 per cycle, times 29. `WindowSummary(30)` gives
`[−1.2938, −1.0449, −0.3598]` for that sensor, and
`tests/test_examples_torch.py` checks it term by term.

It learns nothing and hands over three numbers, so it trips the same check as
`raw_window` below and `build_model` lets it through only when it is named.
`W(1)` becomes `3 × 32`.

### `raw_window` — kept, named, and gated

This is the arrangement removed on 2026-08-28. It is kept because the comparison
that decided the last-cycle stand-in (assumption A-07) is otherwise re-runnable
only at a dead commit, and because a mode
you can only reach by writing a new class is *less* safe than one that names
itself in the run directory.

Building it is refused unless the caller says so in words:

```python
ESTGNN(adjacency, temporal=RawWindow(30))
# ValueError: RawWindow puts 30 numbers on each sensor without learning
# anything across the cycles, so the first graph weight matrix becomes
# (30, 32). Those are multipliers learned over time and shared across
# sensors -- a temporal encoder, inside a layer that is not named one. ...
```

**The model works this out rather than trusting the stage.** It asks whether
the stage holds any parameters:

```python
learns_across_time = any(p.numel() for p in self.temporal.parameters())
self.time_folded_into_graph_layer = self.in_features > 1 and not learns_across_time
```

A stage cannot lie about this, because nothing is asked of it. `LastCycle` and
`MeanWindow` are one number wide, so the answer is no. `LSTMStage` holds
parameters, so the answer is no and correctly so — the graph layer is then
mixing what an encoder produced, not raw cycles. `RawWindow` trips it, and so
does `WindowSummary`, which is three numbers wide and learns nothing; both are
built only when named. So would a hand-written passthrough someone added later.

**Without graph layers the check still runs.** A network built with
`spatial="none"` (assumption A-42) has no graph weight matrix for the cycles to
land in, so they land in the first dense layer instead: `RawWindow(30)` then
hands it 14 × 30 = 420 numbers, and the refusal says its multipliers become
`(420, 128)`. Those multipliers do a temporal stage's work without being named
one, which is what the check exists to stop, so the same flag is asked for.
`models/README.md`, under "A network without graph layers", says what else
changes.

**Its one honest limit.** A stage that holds parameters *and* still passes
cycles through — a learned per-cycle scaling, say — would get past the check.
The check closes the accident; this page closes the deliberate case.

---

## What it costs to put the paper's stage back

Measured, not estimated. `sum(p.numel() ...)` on the real objects:

| Configuration | Parameters |
|---|---|
| The network alone, Table 4 | 61,729 |
| The network with `window_summary` | 61,793 |
| One `nn.LSTM(input_size=1, hidden_size=32)` | 4,480 |
| One `nn.GRU(input_size=1, hidden_size=32)` | 3,360 |
| `LSTMStage`, fourteen cells at hidden 32, projected to 1 | 62,753 |
| The whole model with that stage | 124,482 |
| `TCNStage`, fourteen networks of width 16, kernel 2, four blocks, projected to 1 | 52,881 |
| The whole model with that stage | 114,610 |
| The whole model with the TCN at its default width, 32 | 267,842 |

So the paper's architecture is **roughly twice the size** of the graph stage on
its own, and almost all of the addition is the fourteen dedicated cells. Under
`shared_across_sensors=True` the same stage costs 4,513 instead of 62,753.

It is also about **thirteen times slower per batch**: 22.9 ms against 1.8 ms for
a batch of 32 on this machine, so an epoch over the 14,459 training windows
goes from roughly 0.8 s to roughly 10.4 s.

---

## Worked example

Real readings, few enough to check by hand: FD001 training engine 1, its first
four cycles, and two of its fourteen sensors, T24 (the temperature at the outlet
of the low-pressure compressor) and T50 (the temperature at the outlet of the
low-pressure turbine). Four cycles rather than thirty so that every reading can
be written out. The pipeline builds a four-cycle window when asked for one, and
its four readings are exactly the first four of engine 1's usual thirty-cycle
window.

The readings have been smoothed (assumption A-04) and rescaled: each sensor's
average over the training engines is subtracted, and the result is divided by
that sensor's standard deviation there, the typical size of its departures from
that average (assumption A-03). So −1.0 means one standard deviation below the
training average, not a temperature.

The training engines are the 80 of FD001's 100 that the seed, 42 here, does not
hold back for checking the model during training (assumption A-06), and the
averages and standard deviations are measured on those 80 alone (assumption
A-25). Another seed holds back a different fifth and gives slightly different
numbers: under seed 43, T24's first reading below is −2.032225 rather than
−1.987346. Under seeds 44 and 46 engine 1 is one of those held back, and the
code below fails, because it finds no window of engine 1 among the training
windows.

```python
import numpy as np
import torch
from thesis_gnn_rul_xai.config import PreprocessingConfig
from thesis_gnn_rul_xai.data.pipeline import run_preprocessing
from thesis_gnn_rul_xai.models.temporal import LastCycle, MeanWindow, LSTMStage

prepared = run_preprocessing(PreprocessingConfig(seed=42, window_size=4))
row = int(np.flatnonzero(prepared.train.units == 1)[0])   # engine 1's first window: cycles 1 to 4
names = list(prepared.sensor_symbols)
pair = [names.index("T24"), names.index("T50")]           # [0, 2]
windows = torch.from_numpy(prepared.train.features[row:row + 1, pair])
windows.shape
# torch.Size([1, 2, 4])          one window, two sensors, four cycles
```

`windows` is a PyTorch tensor, an array like a NumPy array that the network's
code works on, of shape `(1, 2, 4)`. Its eight numbers:

| Sensor | Cycle 1 | Cycle 2 | Cycle 3 | Cycle 4 |
|---|---|---|---|---|
| T24 | −1.987346 | −1.603900 | −1.179785 | −0.967728 |
| T50 | −0.995210 | −0.841500 | −0.700499 | −0.770999 |

**`LastCycle` keeps the last column and drops the rest.**

```python
LastCycle(4)(windows)
# tensor([[[-0.9677],
#          [-0.7710]]])          shape (1, 2, 1): cycle 4 of each sensor
```

PyTorch prints four decimal places; the values are T24's −0.967728 and T50's
−0.770999, the last column of the table.

**`MeanWindow` adds up each row and divides by four.**

```python
MeanWindow(4)(windows)
# tensor([[[-1.4347],
#          [-0.8271]]])          shape (1, 2, 1): the average of each sensor
```

```
T24:  (−1.987346 − 1.603900 − 1.179785 − 0.967728) / 4  =  −5.738759 / 4  =  −1.434690
T50:  (−0.995210 − 0.841500 − 0.700499 − 0.770999) / 4  =  −3.308208 / 4  =  −0.827052
```

The two stages hand the graph different numbers from the same window. T24 rises
through all four cycles, so its last reading, −0.967728, sits well above its
average, −1.434690. T50 peaks at cycle 3 and falls back, so its last reading,
−0.770999, is closer to its average, −0.827052. Which of the two a sensor node
carries is therefore a real choice, and this project's (assumption A-07).

**`LSTMStage` learns its own reduction.**

```python
stage = LSTMStage(window_size=4, n_nodes=2, hidden_size=8)
stage(windows).shape
# torch.Size([1, 2, 1])          one number per sensor, from its own network
```

Two recurrent networks, one per sensor, each read their sensor's four readings
in order. `hidden_size=8` keeps the example small (the stage's default is 32,
assumption A-26). The numbers they hand on depend on their random starting
values (assumption A-34) and mean nothing until the stage has been trained, so
only the shape is shown.

The shape is the same in all three cases, and that is the point: whatever the
stage does, the graph layers behind it see one number per sensor unless the
stage says otherwise, and they are told how many by the stage.

`tests/test_examples_torch.py` runs this example and checks every number above
(`test_example_temporal_readme_on_two_real_sensors`).

**Correction, 2026-10-02.** Until this date this example ran on invented
readings, `[[1, 2, 3, 4], [10, 20, 30, 40]]`, which this project does not allow
in a worked example, and the sentence under it said the test file ran it
against the real FD001 windows. No test ran this example: the file's tests use
these stages on real windows elsewhere, but none checked the numbers printed
here. Found while the Resources pages were written and the cited papers checked
against the places that cite them.

---

## Adding another one

Four steps, and the third is the one people forget.

1. Subclass `TemporalStage`. Set `window_size` and `out_features` in
   `__init__`, and implement `forward` for
   `(batch, nodes, window_size) -> (batch, nodes, out_features)`. Call
   `self._check(windows)` first.
2. Add its name to `TemporalStageName` and a branch to
   `build_temporal_stage()`.
3. Add it to `--temporal` in `scripts/train.py`, so that a run using it says so
   in its directory name and in `summary.json`. A stage that cannot be named in
   a stored result is a stage whose numbers cannot be compared with anything —
   rule 3a.
4. Give it a row in the table above, and a worked example in
   `tests/test_examples_torch.py`.

If it departs from what the paper describes, it also needs a numbered entry in
`docs/assumptions/` and that identifier quoted in the code, in words — rule 4.
