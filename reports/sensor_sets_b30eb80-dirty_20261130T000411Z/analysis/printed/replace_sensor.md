code: D:\Main\University\Thesis\Code\Thesis GNN RUL XAI

| Configuration | Paper's set | `P15` held at 21.61 | Held minus as trained | Test engines it moves | Usual set | `NRc` at its average | Usual set minus held | Seeds the usual set is lower | p |
|---|---|---|---|---|---|---|---|---|---|
| The default: last reading, Table 3's graph | 16.604 | 16.634 | +0.030 | 10 to 12 | 16.412 | 17.435 | −0.222 | 4 of 5 | 0.406 |
| Every pair of sensors joined | 19.281 | 19.323 | +0.042 | 11 to 13 | 19.337 | 19.230 | +0.014 | 3 of 5 | 0.942 |
| Graph drawn from correlations | 16.593 | 16.642 | +0.048 | 10 to 13 | 17.507 | 17.436 | +0.865 | 0 of 5 | 0.00086 |
| Random graph | 16.662 | 16.672 | +0.010 | 9 to 11 | 16.786 | 18.026 | +0.113 | 1 of 5 | 0.816 |
| Rewired graph | 16.755 | 16.763 | +0.008 | 9 to 12 | 16.965 | 17.127 | +0.202 | 2 of 5 | 0.528 |
| No graph layers | 16.720 | 16.734 | +0.015 | 9 to 11 | 16.774 | 17.522 | +0.040 | 4 of 5 | 0.814 |
| Window summary in place of the last reading | 13.694 | 12.883 | −0.811 | 29 to 31 | 12.851 | 13.850 | −0.032 | 3 of 5 | 0.912 |
| Convolutional stage (TCN, width 16) | 12.692 | 12.693 | +0.001 | 15 to 21 | 12.744 | 15.856 | +0.051 | 3 of 5 | 0.726 |
| Recurrent stage (LSTM), best held-back pass | 13.391 | 13.414 | +0.023 | 15 to 22 | 13.455 | 14.552 | +0.041 | 2 of 5 | 0.926 |
| Recurrent stage, every pair joined | 13.353 | 13.401 | +0.047 | 17 to 23 | 13.700 | 14.164 | +0.299 | 1 of 5 | 0.198 |
| Recurrent stage, graph drawn from correlations | 13.552 | 13.448 | −0.104 | 14 to 22 | 13.899 | 14.218 | +0.450 | 2 of 5 | 0.291 |
| Recurrent stage, random graph | 13.808 | 13.799 | −0.008 | 18 to 22 | 13.533 | 14.485 | −0.266 | 4 of 5 | 0.459 |
| Recurrent stage, rewired graph | 13.721 | 13.746 | +0.026 | 22 to 22 | 13.959 | 14.999 | +0.212 | 1 of 5 | 0.631 |
| Recurrent stage, no graph layers | 13.131 | 13.081 | −0.050 | 16 to 22 | 13.269 | 14.256 | +0.188 | 3 of 5 | 0.535 |
| Last reading, the paper's procedure | 16.799 | 16.820 | +0.021 | 10 to 12 | 16.856 | 17.626 | +0.036 | 2 of 5 | 0.752 |
| Recurrent stage, the paper's procedure | 16.473 | 16.425 | −0.048 | 22 to 28 | 15.179 | 17.453 | −1.246 | 4 of 5 | 0.065 |
