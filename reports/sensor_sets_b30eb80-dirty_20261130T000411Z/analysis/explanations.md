# Explanations: the paper's fourteen sensors against the usual fourteen, FD001

## default, paper against common: the walk measurement (trained networks, mean ± sd over seeds)

| Measure | paper | common | common minus paper | p |
|---|---|---|---|---|
| Walks staying in their group, share | 0.061 ± 0.034 | 0.112 ± 0.027 | +0.052 | 0.0057 |
| Constant, share of the score's size | 0.504 ± 0.026 | 0.519 ± 0.021 | +0.015 | 0.2192 |
| Walk sizes / size of their sum | 8.182 ± 3.195 | 4.188 ± 1.504 | -3.994 | 0.0416 |
| Connection ranking, authors' gamma vs 0 | 0.874 ± 0.061 | 0.952 ± 0.022 | +0.079 | 0.0322 |
| Flow vs removal, rank correlation | -0.199 ± 0.139 | 0.621 ± 0.136 | +0.820 | 0.0002 |
| Adding: walks | 1.429 ± 0.063 | 1.481 ± 0.060 | +0.052 | 0.2169 |
| Adding: starting sensors | 1.163 ± 0.145 | 1.331 ± 0.121 | +0.168 | 0.0403 |
| Adding: random | 0.953 ± 0.138 | 0.967 ± 0.084 | +0.015 | 0.7978 |
| Removing: walks | 0.662 ± 0.071 | 0.438 ± 0.047 | -0.224 | 0.0085 |
| Removing: starting sensors | 0.924 ± 0.086 | 0.654 ± 0.063 | -0.269 | 0.0069 |
| Removing: random | 1.071 ± 0.073 | 1.010 ± 0.058 | -0.061 | 0.1499 |

| Set | Adding: walks minus random, p (seeds better) | Removing: random minus walks, p (seeds better) |
|---|---|---|
| paper | +0.476, p 0.0008 (5/5) | +0.408, p 0.0000 (5/5) |
| common | +0.513, p 0.0000 (5/5) | +0.572, p 0.0000 (5/5) |

| Set | Stays share: trained minus untrained, p | Constant share: trained minus untrained, p |
|---|---|---|
| paper | -0.105, p 0.0215 | -0.312, p 0.0087 |
| common | -0.010, p 0.6676 | -0.290, p 0.0092 |

Flow against removal over the 37 to 37 connections both graphs have on a seed: paper -0.052 ± 0.141, common 0.641 ± 0.104, difference +0.693, p 0.00043 (after the results).


Connections both graphs have: 37. Spearman between the sets' mean flows 0.885; same seed, paper against common, 0.807 (lowest 0.672); between seeds within paper 0.842 (lowest 0.627), within common 0.888 (lowest 0.791).

| Flow, share of all of it | Networks | paper | common | common minus paper | p |
|---|---|---|---|---|---|
| inside the fan's sensors | trained | 0.245 ± 0.053 | 0.365 ± 0.021 | +0.121 | 0.0178 |
| inside the fan's sensors | untrained | 0.390 ± 0.064 | 0.277 ± 0.096 | -0.113 | 0.0270 |
| inside the core's sensors | trained | 0.013 ± 0.002 | 0.025 ± 0.005 | +0.013 | 0.0069 |
| inside the core's sensors | untrained | 0.010 ± 0.003 | 0.036 ± 0.009 | +0.026 | 0.0042 |
| between T24 and the fan's sensors | trained | 0.110 ± 0.034 | 0.184 ± 0.036 | +0.073 | 0.0055 |
| between T24 and the fan's sensors | untrained | 0.189 ± 0.062 | 0.206 ± 0.037 | +0.017 | 0.4788 |

| Rank | paper: connection, mean flow | common: connection, mean flow |
|---|---|---|
| 1 | Nf-NRf 0.245 | Nf-NRf 0.551 |
| 2 | Nf-BPR 0.239 | Nf-BPR 0.538 |
| 3 | NRf-BPR 0.238 | NRf-BPR 0.537 |
| 4 | T24-T30 0.219 | T24-Nf 0.273 |
| 5 | T50-W32 0.216 | T24-NRf 0.272 |
| 6 | T30-T50 0.212 | T24-BPR 0.266 |
| 7 | P15-Nf 0.211 | T50-W32 0.140 |
| 8 | P15-NRf 0.211 | T30-T50 0.111 |

## window_summary, paper against common: the walk measurement (trained networks, mean ± sd over seeds)

| Measure | paper | common | common minus paper | p |
|---|---|---|---|---|
| Walks staying in their group, share | 0.170 ± 0.030 | 0.179 ± 0.019 | +0.009 | 0.5862 |
| Constant, share of the score's size | 0.560 ± 0.038 | 0.595 ± 0.021 | +0.035 | 0.1390 |
| Walk sizes / size of their sum | 2.977 ± 0.514 | 2.467 ± 0.327 | -0.510 | 0.0661 |
| Connection ranking, authors' gamma vs 0 | 0.960 ± 0.003 | 0.920 ± 0.023 | -0.040 | 0.0186 |
| Flow vs removal, rank correlation | 0.135 ± 0.315 | 0.705 ± 0.040 | +0.571 | 0.0170 |
| Adding: walks | 2.239 ± 0.300 | 1.888 ± 0.220 | -0.352 | 0.1246 |
| Adding: starting sensors | 2.100 ± 0.242 | 1.834 ± 0.203 | -0.266 | 0.1367 |
| Adding: random | 1.607 ± 0.275 | 1.330 ± 0.220 | -0.277 | 0.1331 |
| Removing: walks | 0.705 ± 0.054 | 0.564 ± 0.031 | -0.141 | 0.0192 |
| Removing: starting sensors | 0.968 ± 0.056 | 0.693 ± 0.050 | -0.275 | 0.0043 |
| Removing: random | 1.363 ± 0.126 | 1.242 ± 0.089 | -0.121 | 0.1886 |

| Set | Adding: walks minus random, p (seeds better) | Removing: random minus walks, p (seeds better) |
|---|---|---|
| paper | +0.632, p 0.0000 (5/5) | +0.657, p 0.0001 (5/5) |
| common | +0.558, p 0.0000 (5/5) | +0.677, p 0.0000 (5/5) |

| Set | Stays share: trained minus untrained, p | Constant share: trained minus untrained, p |
|---|---|---|
| paper | +0.015, p 0.5287 | -0.179, p 0.2820 |
| common | +0.076, p 0.0015 | -0.110, p 0.4591 |

Flow against removal over the 37 to 37 connections both graphs have on a seed: paper 0.297 ± 0.268, common 0.758 ± 0.035, difference +0.461, p 0.01895 (after the results).


Connections both graphs have: 37. Spearman between the sets' mean flows 0.907; same seed, paper against common, 0.887 (lowest 0.823); between seeds within paper 0.906 (lowest 0.748), within common 0.931 (lowest 0.845).

| Flow, share of all of it | Networks | paper | common | common minus paper | p |
|---|---|---|---|---|---|
| inside the fan's sensors | trained | 0.429 ± 0.027 | 0.410 ± 0.018 | -0.019 | 0.0695 |
| inside the fan's sensors | untrained | 0.347 ± 0.045 | 0.286 ± 0.032 | -0.061 | 0.0072 |
| inside the core's sensors | trained | 0.010 ± 0.001 | 0.024 ± 0.003 | +0.013 | 0.0002 |
| inside the core's sensors | untrained | 0.011 ± 0.004 | 0.029 ± 0.013 | +0.017 | 0.0197 |
| between T24 and the fan's sensors | trained | 0.205 ± 0.011 | 0.252 ± 0.011 | +0.047 | 0.0002 |
| between T24 and the fan's sensors | untrained | 0.205 ± 0.066 | 0.222 ± 0.051 | +0.018 | 0.2775 |

| Rank | paper: connection, mean flow | common: connection, mean flow |
|---|---|---|
| 1 | Nf-NRf 0.428 | Nf-NRf 0.700 |
| 2 | NRf-BPR 0.418 | Nf-BPR 0.688 |
| 3 | Nf-BPR 0.417 | NRf-BPR 0.688 |
| 4 | P15-NRf 0.377 | T24-Nf 0.428 |
| 5 | P15-Nf 0.377 | T24-NRf 0.427 |
| 6 | P15-BPR 0.367 | T24-BPR 0.422 |
| 7 | T24-Nf 0.295 | T24-T30 0.094 |
| 8 | T24-NRf 0.295 | T24-Ps30 0.085 |

## correlation, paper against common: the walk measurement (trained networks, mean ± sd over seeds)

| Measure | paper | common | common minus paper | p |
|---|---|---|---|---|
| Walks staying in their group, share | 0.118 ± 0.035 | 0.069 ± 0.010 | -0.049 | 0.0247 |
| Constant, share of the score's size | 0.353 ± 0.039 | 0.450 ± 0.054 | +0.098 | 0.0030 |
| Walk sizes / size of their sum | 7.578 ± 1.331 | 10.531 ± 3.524 | +2.953 | 0.0789 |
| Connection ranking, authors' gamma vs 0 | 0.927 ± 0.031 | 0.971 ± 0.009 | +0.044 | 0.0522 |
| Flow vs removal, rank correlation | 0.604 ± 0.047 | 0.230 ± 0.072 | -0.374 | 0.0014 |
| Adding: walks | 1.883 ± 0.202 | 1.863 ± 0.166 | -0.020 | 0.8093 |
| Adding: starting sensors | 1.388 ± 0.104 | 1.377 ± 0.114 | -0.012 | 0.8689 |
| Adding: random | 0.816 ± 0.093 | 0.841 ± 0.100 | +0.026 | 0.5394 |
| Removing: walks | 0.363 ± 0.025 | 0.416 ± 0.036 | +0.054 | 0.0785 |
| Removing: starting sensors | 0.552 ± 0.057 | 0.640 ± 0.075 | +0.087 | 0.0289 |
| Removing: random | 1.005 ± 0.029 | 1.042 ± 0.040 | +0.038 | 0.0967 |

| Set | Adding: walks minus random, p (seeds better) | Removing: random minus walks, p (seeds better) |
|---|---|---|
| paper | +1.067, p 0.0001 (5/5) | +0.642, p 0.0000 (5/5) |
| common | +1.022, p 0.0000 (5/5) | +0.626, p 0.0000 (5/5) |

| Set | Stays share: trained minus untrained, p | Constant share: trained minus untrained, p |
|---|---|---|
| paper | +0.038, p 0.0771 | -0.512, p 0.0003 |
| common | -0.049, p 0.0707 | -0.391, p 0.0010 |

Flow against removal over the 41 to 41 connections both graphs have on a seed: paper 0.604 ± 0.047, common 0.298 ± 0.078, difference -0.306, p 0.00375 (after the results).


Connections both graphs have: 43. Spearman between the sets' mean flows 0.831; same seed, paper against common, 0.748 (lowest 0.640); between seeds within paper 0.882 (lowest 0.765), within common 0.832 (lowest 0.624).

| Flow, share of all of it | Networks | paper | common | common minus paper | p |
|---|---|---|---|---|---|
| inside the fan's sensors | trained | 0.051 ± 0.017 | 0.052 ± 0.005 | +0.001 | 0.9274 |
| inside the fan's sensors | untrained | 0.042 ± 0.005 | 0.027 ± 0.010 | -0.015 | 0.0314 |
| inside the core's sensors | trained | 0.000 ± 0.000 | 0.119 ± 0.021 | +0.119 | 0.0002 |
| inside the core's sensors | untrained | 0.000 ± 0.000 | 0.329 ± 0.118 | +0.329 | 0.0034 |
| between T24 and the fan's sensors | trained | 0.014 ± 0.001 | 0.016 ± 0.002 | +0.002 | 0.0514 |
| between T24 and the fan's sensors | untrained | 0.028 ± 0.006 | 0.014 ± 0.003 | -0.014 | 0.0024 |

| Rank | paper: connection, mean flow | common: connection, mean flow |
|---|---|---|
| 1 | T30-Ps30 0.772 | T30-Ps30 0.787 |
| 2 | T30-T50 0.696 | T30-T50 0.785 |
| 3 | Nf-NRf 0.227 | NRc-Nc 0.738 |
| 4 | Nf-Ps30 0.217 | Nf-NRf 0.336 |
| 5 | Ps30-NRf 0.209 | T30-phi 0.293 |
| 6 | T50-Nf 0.191 | Nf-Ps30 0.265 |
| 7 | T50-Ps30 0.187 | Ps30-NRf 0.265 |
| 8 | T50-NRf 0.148 | T50-Nf 0.264 |

## complete, paper against common: the walk measurement (trained networks, mean ± sd over seeds)

| Measure | paper | common | common minus paper | p |
|---|---|---|---|---|
| Walks staying in their group, share | 1.000 ± 0.000 | 1.000 ± 0.000 | +0.000 | 0.4157 |
| Constant, share of the score's size | 0.539 ± 0.028 | 0.484 ± 0.026 | -0.055 | 0.0647 |
| Walk sizes / size of their sum | 3.610 ± 0.043 | 3.421 ± 0.062 | -0.189 | 0.0003 |
| Connection ranking, authors' gamma vs 0 | 1.000 ± 0.000 | 1.000 ± 0.000 | +0.000 | nan |
| Flow vs removal, rank correlation | 0.254 ± 0.012 | 0.424 ± 0.028 | +0.170 | 0.0004 |
| Adding: walks | 1.268 ± 0.065 | 1.135 ± 0.050 | -0.133 | 0.0012 |
| Adding: starting sensors | 1.268 ± 0.065 | 1.135 ± 0.050 | -0.133 | 0.0012 |
| Adding: random | 1.083 ± 0.063 | 0.905 ± 0.050 | -0.178 | 0.0008 |
| Removing: walks | 0.731 ± 0.025 | 0.738 ± 0.008 | +0.006 | 0.5886 |
| Removing: starting sensors | 0.879 ± 0.028 | 0.884 ± 0.011 | +0.004 | 0.7563 |
| Removing: random | 0.934 ± 0.031 | 0.952 ± 0.010 | +0.018 | 0.2679 |

| Set | Adding: walks minus random, p (seeds better) | Removing: random minus walks, p (seeds better) |
|---|---|---|
| paper | +0.185, p 0.0000 (5/5) | +0.203, p 0.0000 (5/5) |
| common | +0.230, p 0.0000 (5/5) | +0.214, p 0.0000 (5/5) |

| Set | Stays share: trained minus untrained, p | Constant share: trained minus untrained, p |
|---|---|---|
| paper | -0.000, p 0.2028 | -0.358, p 0.0002 |
| common | +0.000, p 0.8614 | -0.401, p 0.0005 |

Flow against removal over the 78 to 78 connections both graphs have on a seed: paper 0.276 ± 0.018, common 0.460 ± 0.037, difference +0.184, p 0.00097 (after the results).


Connections both graphs have: 78. Spearman between the sets' mean flows 0.943; same seed, paper against common, 0.936 (lowest 0.908); between seeds within paper 0.989 (lowest 0.977), within common 0.994 (lowest 0.989).

| Flow, share of all of it | Networks | paper | common | common minus paper | p |
|---|---|---|---|---|---|
| inside the fan's sensors | trained | 0.089 ± 0.001 | 0.048 ± 0.001 | -0.041 | 0.0000 |
| inside the fan's sensors | untrained | 0.086 ± 0.002 | 0.046 ± 0.001 | -0.039 | 0.0000 |
| inside the core's sensors | trained | 0.007 ± 0.000 | 0.029 ± 0.000 | +0.022 | 0.0000 |
| inside the core's sensors | untrained | 0.007 ± 0.001 | 0.029 ± 0.001 | +0.022 | 0.0000 |
| between T24 and the fan's sensors | trained | 0.062 ± 0.000 | 0.048 ± 0.000 | -0.015 | 0.0000 |
| between T24 and the fan's sensors | untrained | 0.061 ± 0.001 | 0.046 ± 0.001 | -0.014 | 0.0000 |

| Rank | paper: connection, mean flow | common: connection, mean flow |
|---|---|---|
| 1 | T30-Ps30 0.062 | T30-Ps30 0.057 |
| 2 | Nf-NRf 0.062 | T50-htBleed 0.057 |
| 3 | T30-T50 0.062 | T30-T50 0.057 |
| 4 | T30-htBleed 0.061 | T30-htBleed 0.057 |
| 5 | T50-htBleed 0.061 | T50-Ps30 0.057 |
| 6 | Nf-Ps30 0.061 | Ps30-htBleed 0.057 |
| 7 | T50-Ps30 0.061 | T24-T30 0.057 |
| 8 | T24-T30 0.061 | Nf-NRf 0.057 |

## lstm, paper against common: the walk measurement (trained networks, mean ± sd over seeds)

| Measure | paper | common | common minus paper | p |
|---|---|---|---|---|
| Walks staying in their group, share | 0.165 ± 0.031 | 0.144 ± 0.022 | -0.021 | 0.2588 |
| Constant, share of the score's size | 0.121 ± 0.044 | 0.121 ± 0.072 | +0.000 | 0.9983 |
| Walk sizes / size of their sum | 2.237 ± 0.346 | 1.984 ± 0.226 | -0.252 | 0.0837 |
| Connection ranking, authors' gamma vs 0 | 0.958 ± 0.047 | 0.991 ± 0.008 | +0.033 | 0.2341 |
| Flow vs removal, rank correlation | 0.351 ± 0.143 | 0.497 ± 0.145 | +0.147 | 0.0001 |
| Adding: walks | 0.924 ± 0.144 | 0.924 ± 0.246 | -0.000 | 0.9961 |
| Adding: starting sensors | 0.803 ± 0.113 | 0.837 ± 0.236 | +0.034 | 0.7292 |
| Adding: random | 0.476 ± 0.104 | 0.509 ± 0.197 | +0.033 | 0.7323 |
| Removing: walks | 0.803 ± 0.065 | 0.885 ± 0.125 | +0.081 | 0.1707 |
| Removing: starting sensors | 1.127 ± 0.098 | 1.181 ± 0.147 | +0.054 | 0.5010 |
| Removing: random | 1.329 ± 0.098 | 1.401 ± 0.164 | +0.073 | 0.3602 |

| Set | Adding: walks minus random, p (seeds better) | Removing: random minus walks, p (seeds better) |
|---|---|---|
| paper | +0.448, p 0.0001 (5/5) | +0.525, p 0.0000 (5/5) |
| common | +0.414, p 0.0005 (5/5) | +0.516, p 0.0000 (5/5) |

| Set | Stays share: trained minus untrained, p | Constant share: trained minus untrained, p |
|---|---|---|
| paper | -0.001, p 0.9704 | -0.846, p 0.0000 |
| common | +0.026, p 0.4879 | -0.849, p 0.0000 |

Flow against removal over the 37 to 37 connections both graphs have on a seed: paper 0.403 ± 0.135, common 0.509 ± 0.149, difference +0.106, p 0.03318 (after the results).


Connections both graphs have: 37. Spearman between the sets' mean flows 0.649; same seed, paper against common, 0.459 (lowest -0.023); between seeds within paper 0.457 (lowest 0.025), within common 0.437 (lowest 0.231).

| Flow, share of all of it | Networks | paper | common | common minus paper | p |
|---|---|---|---|---|---|
| inside the fan's sensors | trained | 0.174 ± 0.030 | 0.151 ± 0.013 | -0.023 | 0.1708 |
| inside the fan's sensors | untrained | 0.265 ± 0.089 | 0.141 ± 0.118 | -0.124 | 0.0928 |
| inside the core's sensors | trained | 0.024 ± 0.003 | 0.052 ± 0.006 | +0.028 | 0.0015 |
| inside the core's sensors | untrained | 0.030 ± 0.005 | 0.072 ± 0.032 | +0.042 | 0.0388 |
| between T24 and the fan's sensors | trained | 0.095 ± 0.029 | 0.114 ± 0.026 | +0.020 | 0.1577 |
| between T24 and the fan's sensors | untrained | 0.099 ± 0.033 | 0.096 ± 0.031 | -0.004 | 0.8523 |

| Rank | paper: connection, mean flow | common: connection, mean flow |
|---|---|---|
| 1 | NRf-BPR 0.197 | NRf-BPR 0.293 |
| 2 | Nf-NRf 0.185 | Nf-NRf 0.274 |
| 3 | Nf-BPR 0.174 | Nf-BPR 0.253 |
| 4 | Nc-phi 0.171 | T24-NRf 0.220 |
| 5 | T50-Nc 0.167 | T24-BPR 0.201 |
| 6 | T50-W32 0.163 | T24-Nf 0.193 |
| 7 | P30-Nc 0.161 | T24-Ps30 0.122 |
| 8 | P30-phi 0.159 | T50-W32 0.122 |

## lstm_paper_procedure, paper against common: the walk measurement (trained networks, mean ± sd over seeds)

| Measure | paper | common | common minus paper | p |
|---|---|---|---|---|
| Walks staying in their group, share | 0.133 ± 0.016 | 0.124 ± 0.031 | -0.010 | 0.4997 |
| Constant, share of the score's size | 0.478 ± 0.089 | 0.473 ± 0.135 | -0.005 | 0.9557 |
| Walk sizes / size of their sum | 4.919 ± 1.126 | 4.529 ± 0.855 | -0.390 | 0.6429 |
| Connection ranking, authors' gamma vs 0 | 0.947 ± 0.042 | 0.939 ± 0.021 | -0.008 | 0.6959 |
| Flow vs removal, rank correlation | 0.632 ± 0.141 | 0.628 ± 0.149 | -0.003 | 0.9667 |
| Adding: walks | 2.205 ± 0.328 | 1.925 ± 0.102 | -0.280 | 0.0733 |
| Adding: starting sensors | 1.997 ± 0.204 | 1.908 ± 0.162 | -0.089 | 0.3805 |
| Adding: random | 1.389 ± 0.223 | 1.192 ± 0.106 | -0.197 | 0.0987 |
| Removing: walks | 1.016 ± 0.064 | 0.988 ± 0.166 | -0.028 | 0.7518 |
| Removing: starting sensors | 1.424 ± 0.132 | 1.345 ± 0.168 | -0.079 | 0.5284 |
| Removing: random | 1.645 ± 0.145 | 1.620 ± 0.201 | -0.026 | 0.8493 |

| Set | Adding: walks minus random, p (seeds better) | Removing: random minus walks, p (seeds better) |
|---|---|---|
| paper | +0.816, p 0.0002 (5/5) | +0.630, p 0.0004 (5/5) |
| common | +0.733, p 0.0000 (5/5) | +0.631, p 0.0001 (5/5) |

| Set | Stays share: trained minus untrained, p | Constant share: trained minus untrained, p |
|---|---|---|
| paper | -0.032, p 0.2773 | -0.489, p 0.0006 |
| common | +0.006, p 0.8430 | -0.497, p 0.0020 |

Flow against removal over the 37 to 37 connections both graphs have on a seed: paper 0.687 ± 0.126, common 0.655 ± 0.149, difference -0.033, p 0.54267 (after the results).


Connections both graphs have: 37. Spearman between the sets' mean flows 0.758; same seed, paper against common, 0.717 (lowest 0.567); between seeds within paper 0.635 (lowest 0.287), within common 0.615 (lowest 0.317).

| Flow, share of all of it | Networks | paper | common | common minus paper | p |
|---|---|---|---|---|---|
| inside the fan's sensors | trained | 0.214 ± 0.010 | 0.170 ± 0.041 | -0.044 | 0.0829 |
| inside the fan's sensors | untrained | 0.265 ± 0.089 | 0.141 ± 0.118 | -0.124 | 0.0934 |
| inside the core's sensors | trained | 0.018 ± 0.002 | 0.049 ± 0.007 | +0.030 | 0.0011 |
| inside the core's sensors | untrained | 0.030 ± 0.005 | 0.072 ± 0.032 | +0.042 | 0.0392 |
| between T24 and the fan's sensors | trained | 0.114 ± 0.019 | 0.123 ± 0.040 | +0.009 | 0.6192 |
| between T24 and the fan's sensors | untrained | 0.100 ± 0.033 | 0.096 ± 0.031 | -0.004 | 0.8505 |

| Rank | paper: connection, mean flow | common: connection, mean flow |
|---|---|---|
| 1 | T50-W32 0.406 | NRf-BPR 0.361 |
| 2 | T50-Nc 0.273 | Nf-NRf 0.346 |
| 3 | Nf-NRf 0.258 | Nf-BPR 0.338 |
| 4 | Nf-BPR 0.253 | T24-NRf 0.259 |
| 5 | NRf-BPR 0.247 | T24-BPR 0.250 |
| 6 | Nc-W32 0.225 | T24-Nf 0.233 |
| 7 | T50-W31 0.221 | NRc-phi 0.161 |
| 8 | P15-Nf 0.215 | T50-W32 0.159 |

## default, common against check: the walk measurement (trained networks, mean ± sd over seeds)

| Measure | common | check | check minus common | p |
|---|---|---|---|---|
| Walks staying in their group, share | 0.112 ± 0.027 | 0.099 ± 0.041 | -0.013 | 0.1716 |
| Constant, share of the score's size | 0.519 ± 0.021 | 0.507 ± 0.025 | -0.012 | 0.1480 |
| Walk sizes / size of their sum | 4.188 ± 1.504 | 4.006 ± 1.588 | -0.182 | 0.4929 |
| Connection ranking, authors' gamma vs 0 | 0.952 ± 0.022 | 0.956 ± 0.024 | +0.004 | 0.3417 |
| Flow vs removal, rank correlation | 0.621 ± 0.136 | 0.527 ± 0.092 | -0.093 | 0.0814 |
| Adding: walks | 1.481 ± 0.060 | 1.425 ± 0.085 | -0.055 | 0.0105 |
| Adding: starting sensors | 1.331 ± 0.121 | 1.307 ± 0.146 | -0.024 | 0.3883 |
| Adding: random | 0.967 ± 0.084 | 0.954 ± 0.122 | -0.013 | 0.6649 |
| Removing: walks | 0.438 ± 0.047 | 0.501 ± 0.078 | +0.063 | 0.1224 |
| Removing: starting sensors | 0.654 ± 0.063 | 0.700 ± 0.100 | +0.046 | 0.1389 |
| Removing: random | 1.010 ± 0.058 | 1.028 ± 0.079 | +0.017 | 0.4281 |

| Set | Adding: walks minus random, p (seeds better) | Removing: random minus walks, p (seeds better) |
|---|---|---|
| common | +0.513, p 0.0000 (5/5) | +0.572, p 0.0000 (5/5) |
| check | +0.471, p 0.0001 (5/5) | +0.527, p 0.0000 (5/5) |

| Set | Stays share: trained minus untrained, p | Constant share: trained minus untrained, p |
|---|---|---|
| common | -0.010, p 0.6676 | -0.290, p 0.0092 |
| check | -0.017, p 0.5547 | -0.303, p 0.0114 |

Flow against removal over the 46 to 46 connections both graphs have on a seed: common 0.621 ± 0.136, check 0.516 ± 0.099, difference -0.105, p 0.04792 (after the results).


Connections both graphs have: 46. Spearman between the sets' mean flows 0.952; same seed, common against check, 0.943 (lowest 0.900); between seeds within common 0.870 (lowest 0.754), within check 0.837 (lowest 0.650).

| Flow, share of all of it | Networks | common | check | check minus common | p |
|---|---|---|---|---|---|
| inside the fan's sensors | trained | 0.365 ± 0.021 | 0.327 ± 0.047 | -0.038 | 0.1152 |
| inside the fan's sensors | untrained | 0.277 ± 0.096 | 0.277 ± 0.094 | -0.000 | 0.9751 |
| inside the core's sensors | trained | 0.025 ± 0.005 | 0.024 ± 0.004 | -0.001 | 0.2563 |
| inside the core's sensors | untrained | 0.036 ± 0.009 | 0.036 ± 0.008 | -0.000 | 0.6794 |
| between T24 and the fan's sensors | trained | 0.184 ± 0.036 | 0.192 ± 0.021 | +0.008 | 0.3737 |
| between T24 and the fan's sensors | untrained | 0.206 ± 0.037 | 0.182 ± 0.038 | -0.024 | 0.0077 |

| Rank | common: connection, mean flow | check: connection, mean flow |
|---|---|---|
| 1 | Nf-NRf 0.551 | Nf-NRf 0.481 |
| 2 | Nf-BPR 0.538 | Nf-BPR 0.471 |
| 3 | NRf-BPR 0.537 | NRf-BPR 0.470 |
| 4 | T24-Nf 0.273 | T24-Nf 0.283 |
| 5 | T24-NRf 0.272 | T24-NRf 0.282 |
| 6 | T24-BPR 0.266 | T24-BPR 0.275 |
| 7 | T50-W32 0.140 | T50-W32 0.124 |
| 8 | T30-T50 0.111 | T24-T30 0.121 |

## lstm, common against check: the walk measurement (trained networks, mean ± sd over seeds)

| Measure | common | check | check minus common | p |
|---|---|---|---|---|
| Walks staying in their group, share | 0.144 ± 0.022 | 0.145 ± 0.058 | +0.001 | 0.9545 |
| Constant, share of the score's size | 0.121 ± 0.072 | 0.118 ± 0.037 | -0.003 | 0.9189 |
| Walk sizes / size of their sum | 1.984 ± 0.226 | 2.099 ± 0.249 | +0.115 | 0.3356 |
| Connection ranking, authors' gamma vs 0 | 0.991 ± 0.008 | 0.986 ± 0.014 | -0.005 | 0.1833 |
| Flow vs removal, rank correlation | 0.497 ± 0.145 | 0.445 ± 0.208 | -0.052 | 0.7005 |
| Adding: walks | 0.924 ± 0.246 | 0.868 ± 0.118 | -0.056 | 0.5400 |
| Adding: starting sensors | 0.837 ± 0.236 | 0.807 ± 0.111 | -0.031 | 0.7115 |
| Adding: random | 0.509 ± 0.197 | 0.456 ± 0.128 | -0.053 | 0.5447 |
| Removing: walks | 0.885 ± 0.125 | 0.831 ± 0.041 | -0.054 | 0.2714 |
| Removing: starting sensors | 1.181 ± 0.147 | 1.101 ± 0.058 | -0.079 | 0.1642 |
| Removing: random | 1.401 ± 0.164 | 1.312 ± 0.050 | -0.089 | 0.2107 |

| Set | Adding: walks minus random, p (seeds better) | Removing: random minus walks, p (seeds better) |
|---|---|---|
| common | +0.414, p 0.0005 (5/5) | +0.516, p 0.0000 (5/5) |
| check | +0.412, p 0.0017 (5/5) | +0.481, p 0.0000 (5/5) |

| Set | Stays share: trained minus untrained, p | Constant share: trained minus untrained, p |
|---|---|---|
| common | +0.026, p 0.4879 | -0.849, p 0.0000 |
| check | +0.032, p 0.5590 | -0.852, p 0.0000 |

Flow against removal over the 46 to 46 connections both graphs have on a seed: common 0.497 ± 0.145, check 0.461 ± 0.195, difference -0.036, p 0.79164 (after the results).


Connections both graphs have: 46. Spearman between the sets' mean flows 0.883; same seed, common against check, 0.678 (lowest 0.510); between seeds within common 0.381 (lowest 0.135), within check 0.240 (lowest -0.029).

| Flow, share of all of it | Networks | common | check | check minus common | p |
|---|---|---|---|---|---|
| inside the fan's sensors | trained | 0.151 ± 0.013 | 0.154 ± 0.029 | +0.003 | 0.8261 |
| inside the fan's sensors | untrained | 0.141 ± 0.118 | 0.139 ± 0.118 | -0.002 | 0.6313 |
| inside the core's sensors | trained | 0.052 ± 0.006 | 0.052 ± 0.005 | +0.000 | 0.8963 |
| inside the core's sensors | untrained | 0.072 ± 0.032 | 0.069 ± 0.031 | -0.003 | 0.0489 |
| between T24 and the fan's sensors | trained | 0.114 ± 0.026 | 0.084 ± 0.038 | -0.030 | 0.1927 |
| between T24 and the fan's sensors | untrained | 0.096 ± 0.031 | 0.088 ± 0.033 | -0.007 | 0.1401 |

| Rank | common: connection, mean flow | check: connection, mean flow |
|---|---|---|
| 1 | NRf-BPR 0.293 | NRf-BPR 0.281 |
| 2 | Nf-NRf 0.274 | Nf-NRf 0.273 |
| 3 | Nf-BPR 0.253 | Nf-BPR 0.257 |
| 4 | T24-NRf 0.220 | T24-NRf 0.161 |
| 5 | T24-BPR 0.201 | T24-Nf 0.138 |
| 6 | T24-Nf 0.193 | T24-BPR 0.133 |
| 7 | T24-Ps30 0.122 | T50-W32 0.123 |
| 8 | T50-W32 0.122 | T50-Nc 0.118 |

## default, paper against common: shap, mean size per sensor over the 100 test windows (cycles), mean over 5 and 5 seeds

Spearman over the 13 shared sensors: sets' means 0.736; same seed 0.719 (lowest 0.582); within paper 0.889 (lowest 0.714); within common 0.875 (lowest 0.758).

| Sensor | paper | rank | common | rank | common minus paper, p |
|---|---|---|---|---|---|
| T24 | 8.105 ± 0.401 | 1 | 7.265 ± 0.317 | 1 | -0.840, p 0.0337 |
| T30 | 6.554 ± 0.365 | 4 | 6.151 ± 0.394 | 6 | -0.403, p 0.1734 |
| T50 | 6.520 ± 1.452 | 5 | 4.785 ± 0.875 | 10 | -1.736, p 0.0193 |
| P15 | 1.062 ± 0.302 | 14 | — | — | — |
| P30 | 3.972 ± 0.690 | 11 | 4.433 ± 0.761 | 12 | +0.461, p 0.1988 |
| Nf | 4.799 ± 0.851 | 7 | 6.611 ± 0.296 | 2 | +1.812, p 0.0029 |
| Nc | 8.099 ± 0.825 | 2 | 6.166 ± 0.170 | 5 | -1.933, p 0.0046 |
| Ps30 | 4.430 ± 0.563 | 9 | 4.562 ± 0.753 | 11 | +0.132, p 0.6630 |
| phi | 3.283 ± 0.542 | 12 | 3.733 ± 0.529 | 14 | +0.450, p 0.1032 |
| NRf | 4.683 ± 0.849 | 8 | 6.451 ± 0.310 | 3 | +1.768, p 0.0027 |
| BPR | 4.061 ± 0.785 | 10 | 5.577 ± 0.292 | 8 | +1.515, p 0.0024 |
| htBleed | 5.827 ± 0.329 | 6 | 5.084 ± 0.155 | 9 | -0.743, p 0.0127 |
| W31 | 7.092 ± 0.729 | 3 | 6.062 ± 0.331 | 7 | -1.030, p 0.0162 |
| W32 | 2.919 ± 0.427 | 13 | 3.873 ± 0.470 | 13 | +0.955, p 0.0299 |
| NRc | — | — | 6.185 ± 0.160 | 4 | — |

Sum over the fourteen: paper 71.406 ± 3.495, common 76.938 ± 1.461.

## default, paper against common: walks, mean size per sensor over the 100 test windows (score), mean over 5 and 5 seeds

Spearman over the 13 shared sensors: sets' means 0.604; same seed 0.511 (lowest 0.198); within paper 0.755 (lowest 0.412); within common 0.923 (lowest 0.819).

| Sensor | paper | rank | common | rank | common minus paper, p |
|---|---|---|---|---|---|
| T24 | 0.327 ± 0.016 | 1 | 0.312 ± 0.013 | 1 | -0.015, p 0.0787 |
| T30 | 0.280 ± 0.028 | 2 | 0.183 ± 0.024 | 5 | -0.097, p 0.0047 |
| T50 | 0.208 ± 0.037 | 11 | 0.130 ± 0.027 | 12 | -0.078, p 0.0154 |
| P15 | 0.077 ± 0.009 | 14 | — | — | — |
| P30 | 0.225 ± 0.030 | 9 | 0.142 ± 0.026 | 11 | -0.083, p 0.0237 |
| Nf | 0.236 ± 0.020 | 6 | 0.307 ± 0.017 | 2 | +0.071, p 0.0033 |
| Nc | 0.265 ± 0.020 | 4 | 0.163 ± 0.017 | 7 | -0.101, p 0.0008 |
| Ps30 | 0.231 ± 0.025 | 8 | 0.147 ± 0.024 | 9 | -0.084, p 0.0132 |
| phi | 0.212 ± 0.040 | 10 | 0.110 ± 0.021 | 13 | -0.102, p 0.0140 |
| NRf | 0.234 ± 0.022 | 7 | 0.304 ± 0.018 | 3 | +0.070, p 0.0046 |
| BPR | 0.204 ± 0.020 | 12 | 0.264 ± 0.013 | 4 | +0.060, p 0.0018 |
| htBleed | 0.239 ± 0.031 | 5 | 0.143 ± 0.020 | 10 | -0.095, p 0.0045 |
| W31 | 0.276 ± 0.041 | 3 | 0.175 ± 0.029 | 6 | -0.101, p 0.0033 |
| W32 | 0.164 ± 0.021 | 13 | 0.105 ± 0.018 | 14 | -0.059, p 0.0051 |
| NRc | — | — | 0.162 ± 0.017 | 8 | — |

Sum over the fourteen: paper 3.175 ± 0.231, common 2.647 ± 0.205.

## lstm, paper against common: shap, mean size per sensor over the 100 test windows (cycles), mean over 5 and 5 seeds

Spearman over the 13 shared sensors: sets' means 0.797; same seed 0.571 (lowest 0.352); within paper 0.561 (lowest 0.159); within common 0.723 (lowest 0.456).

| Sensor | paper | rank | common | rank | common minus paper, p |
|---|---|---|---|---|---|
| T24 | 5.802 ± 0.999 | 5 | 5.702 ± 0.644 | 7 | -0.099, p 0.8319 |
| T30 | 2.031 ± 0.134 | 13 | 1.782 ± 0.338 | 14 | -0.249, p 0.2849 |
| T50 | 5.002 ± 1.643 | 8 | 4.424 ± 0.995 | 8 | -0.578, p 0.4805 |
| P15 | 0.560 ± 0.278 | 14 | — | — | — |
| P30 | 7.396 ± 1.264 | 3 | 6.185 ± 2.275 | 5 | -1.211, p 0.2267 |
| Nf | 5.577 ± 1.481 | 6 | 6.734 ± 1.725 | 4 | +1.157, p 0.3639 |
| Nc | 9.387 ± 2.628 | 1 | 4.240 ± 1.717 | 9 | -5.147, p 0.0030 |
| Ps30 | 6.188 ± 1.673 | 4 | 8.439 ± 1.345 | 1 | +2.250, p 0.0898 |
| phi | 5.135 ± 1.323 | 7 | 5.998 ± 2.171 | 6 | +0.863, p 0.5558 |
| NRf | 7.919 ± 2.052 | 2 | 8.175 ± 1.011 | 2 | +0.256, p 0.7711 |
| BPR | 4.222 ± 1.779 | 10 | 3.564 ± 1.182 | 11 | -0.659, p 0.5654 |
| htBleed | 3.265 ± 1.174 | 11 | 2.817 ± 0.684 | 12 | -0.448, p 0.3465 |
| W31 | 4.931 ± 2.201 | 9 | 3.957 ± 1.047 | 10 | -0.974, p 0.2723 |
| W32 | 3.136 ± 1.569 | 12 | 2.513 ± 0.915 | 13 | -0.623, p 0.2231 |
| NRc | — | — | 6.759 ± 2.250 | 3 | — |

Sum over the fourteen: paper 70.550 ± 4.782, common 71.289 ± 4.948.

## lstm, paper against common: walks, mean size per sensor over the 100 test windows (score), mean over 5 and 5 seeds

Spearman over the 13 shared sensors: sets' means 0.896; same seed 0.636 (lowest 0.478); within paper 0.603 (lowest 0.324); within common 0.452 (lowest 0.121).

| Sensor | paper | rank | common | rank | common minus paper, p |
|---|---|---|---|---|---|
| T24 | 0.262 ± 0.047 | 6 | 0.273 ± 0.073 | 5 | +0.011, p 0.7500 |
| T30 | 0.126 ± 0.053 | 13 | 0.112 ± 0.040 | 14 | -0.014, p 0.5739 |
| T50 | 0.196 ± 0.073 | 10 | 0.219 ± 0.059 | 10 | +0.023, p 0.6098 |
| P15 | 0.094 ± 0.031 | 14 | — | — | — |
| P30 | 0.289 ± 0.072 | 4 | 0.289 ± 0.099 | 4 | -0.000, p 0.9925 |
| Nf | 0.242 ± 0.035 | 7 | 0.249 ± 0.082 | 8 | +0.007, p 0.9007 |
| Nc | 0.468 ± 0.074 | 1 | 0.264 ± 0.098 | 6 | -0.205, p 0.0164 |
| Ps30 | 0.339 ± 0.057 | 2 | 0.400 ± 0.086 | 1 | +0.061, p 0.1156 |
| phi | 0.289 ± 0.086 | 5 | 0.303 ± 0.114 | 3 | +0.014, p 0.8189 |
| NRf | 0.324 ± 0.069 | 3 | 0.326 ± 0.058 | 2 | +0.002, p 0.9534 |
| BPR | 0.222 ± 0.099 | 8 | 0.185 ± 0.089 | 11 | -0.038, p 0.3793 |
| htBleed | 0.178 ± 0.083 | 11 | 0.175 ± 0.074 | 12 | -0.003, p 0.8835 |
| W31 | 0.207 ± 0.052 | 9 | 0.223 ± 0.030 | 9 | +0.016, p 0.3597 |
| W32 | 0.127 ± 0.045 | 12 | 0.120 ± 0.046 | 13 | -0.007, p 0.1757 |
| NRc | — | — | 0.262 ± 0.085 | 7 | — |

Sum over the fourteen: paper 3.364 ± 0.279, common 3.398 ± 0.294.

## tcn16, paper against common: shap, mean size per sensor over the 100 test windows (cycles), mean over 5 and 5 seeds

Spearman over the 13 shared sensors: sets' means 0.643; same seed 0.663 (lowest 0.555); within paper 0.748 (lowest 0.484); within common 0.638 (lowest 0.374).

| Sensor | paper | rank | common | rank | common minus paper, p |
|---|---|---|---|---|---|
| T24 | 6.391 ± 1.591 | 5 | 6.049 ± 1.463 | 5 | -0.342, p 0.4747 |
| T30 | 1.923 ± 0.839 | 13 | 2.019 ± 1.433 | 14 | +0.095, p 0.7614 |
| T50 | 5.893 ± 2.532 | 6 | 5.445 ± 2.624 | 7 | -0.448, p 0.0949 |
| P15 | 0.301 ± 0.100 | 14 | — | — | — |
| P30 | 3.784 ± 1.360 | 10 | 3.968 ± 1.477 | 8 | +0.183, p 0.7876 |
| Nf | 7.123 ± 1.709 | 3 | 6.586 ± 0.716 | 4 | -0.537, p 0.5549 |
| Nc | 9.230 ± 1.660 | 1 | 3.191 ± 0.879 | 12 | -6.039, p 0.0002 |
| Ps30 | 6.696 ± 0.434 | 4 | 7.081 ± 0.413 | 3 | +0.386, p 0.1392 |
| phi | 4.843 ± 1.150 | 7 | 5.499 ± 1.319 | 6 | +0.656, p 0.0122 |
| NRf | 8.694 ± 1.173 | 2 | 8.576 ± 1.132 | 2 | -0.118, p 0.8731 |
| BPR | 3.917 ± 0.733 | 9 | 3.760 ± 0.785 | 11 | -0.157, p 0.7254 |
| htBleed | 4.734 ± 0.777 | 8 | 3.815 ± 1.021 | 10 | -0.919, p 0.0739 |
| W31 | 3.511 ± 0.242 | 11 | 3.846 ± 0.846 | 9 | +0.336, p 0.4734 |
| W32 | 2.139 ± 0.462 | 12 | 2.349 ± 0.679 | 13 | +0.210, p 0.3545 |
| NRc | — | — | 10.092 ± 3.545 | 1 | — |

Sum over the fourteen: paper 69.180 ± 4.087, common 72.276 ± 7.185.

## lstm_paper_procedure, paper against common: shap, mean size per sensor over the 100 test windows (cycles), mean over 5 and 5 seeds

Spearman over the 13 shared sensors: sets' means 0.753; same seed 0.584 (lowest 0.148); within paper 0.770 (lowest 0.571); within common 0.703 (lowest 0.357).

| Sensor | paper | rank | common | rank | common minus paper, p |
|---|---|---|---|---|---|
| T24 | 7.427 ± 2.057 | 5 | 6.722 ± 2.760 | 7 | -0.705, p 0.7364 |
| T30 | 3.492 ± 1.358 | 11 | 2.557 ± 0.732 | 14 | -0.935, p 0.2878 |
| T50 | 8.170 ± 2.006 | 3 | 7.135 ± 1.256 | 6 | -1.034, p 0.4631 |
| P15 | 1.817 ± 0.788 | 14 | — | — | — |
| P30 | 6.410 ± 0.293 | 7 | 12.508 ± 2.050 | 1 | +6.098, p 0.0022 |
| Nf | 7.782 ± 1.239 | 4 | 6.562 ± 1.335 | 8 | -1.219, p 0.0871 |
| Nc | 8.757 ± 1.355 | 2 | 7.163 ± 2.213 | 5 | -1.594, p 0.1179 |
| Ps30 | 6.736 ± 0.807 | 6 | 6.510 ± 0.996 | 9 | -0.226, p 0.6972 |
| phi | 6.408 ± 0.952 | 8 | 7.780 ± 1.331 | 4 | +1.372, p 0.0407 |
| NRf | 8.913 ± 1.235 | 1 | 9.253 ± 2.479 | 3 | +0.339, p 0.8121 |
| BPR | 5.360 ± 1.290 | 9 | 4.941 ± 0.683 | 10 | -0.419, p 0.4665 |
| htBleed | 3.159 ± 0.716 | 13 | 3.522 ± 0.585 | 13 | +0.363, p 0.5270 |
| W31 | 4.410 ± 0.850 | 10 | 4.738 ± 1.360 | 11 | +0.327, p 0.6073 |
| W32 | 3.274 ± 1.130 | 12 | 4.105 ± 1.320 | 12 | +0.831, p 0.4235 |
| NRc | — | — | 9.763 ± 1.202 | 2 | — |

Sum over the fourteen: paper 82.114 ± 5.412, common 93.257 ± 7.581.

## lstm_paper_procedure, paper against common: walks, mean size per sensor over the 100 test windows (score), mean over 5 and 5 seeds

Spearman over the 13 shared sensors: sets' means 0.456; same seed 0.401 (lowest -0.099); within paper 0.499 (lowest 0.187); within common 0.338 (lowest 0.082).

| Sensor | paper | rank | common | rank | common minus paper, p |
|---|---|---|---|---|---|
| T24 | 0.471 ± 0.131 | 3 | 0.400 ± 0.133 | 3 | -0.071, p 0.3091 |
| T30 | 0.169 ± 0.089 | 13 | 0.194 ± 0.113 | 14 | +0.025, p 0.7386 |
| T50 | 0.482 ± 0.167 | 1 | 0.368 ± 0.061 | 6 | -0.115, p 0.2249 |
| P15 | 0.093 ± 0.024 | 14 | — | — | — |
| P30 | 0.351 ± 0.035 | 6 | 0.378 ± 0.100 | 4 | +0.028, p 0.5230 |
| Nf | 0.435 ± 0.069 | 5 | 0.342 ± 0.085 | 8 | -0.093, p 0.1348 |
| Nc | 0.481 ± 0.122 | 2 | 0.229 ± 0.083 | 13 | -0.251, p 0.0163 |
| Ps30 | 0.341 ± 0.091 | 7 | 0.359 ± 0.085 | 7 | +0.019, p 0.6231 |
| phi | 0.331 ± 0.167 | 9 | 0.533 ± 0.384 | 2 | +0.202, p 0.1221 |
| NRf | 0.437 ± 0.091 | 4 | 0.369 ± 0.080 | 5 | -0.068, p 0.4024 |
| BPR | 0.334 ± 0.079 | 8 | 0.306 ± 0.107 | 9 | -0.028, p 0.3742 |
| htBleed | 0.283 ± 0.118 | 11 | 0.257 ± 0.125 | 11 | -0.027, p 0.7729 |
| W31 | 0.313 ± 0.058 | 10 | 0.303 ± 0.115 | 10 | -0.010, p 0.8826 |
| W32 | 0.204 ± 0.051 | 12 | 0.244 ± 0.061 | 12 | +0.040, p 0.2535 |
| NRc | — | — | 0.536 ± 0.240 | 1 | — |

Sum over the fourteen: paper 4.725 ± 0.564, common 4.819 ± 1.274.

## default, common against check: shap, mean size per sensor over the 100 test windows (cycles), mean over 5 and 5 seeds

Spearman over the 14 shared sensors: sets' means 0.943; same seed 0.892 (lowest 0.780); within common 0.867 (lowest 0.754); within check 0.902 (lowest 0.763).

| Sensor | common | rank | check | rank | check minus common, p |
|---|---|---|---|---|---|
| T24 | 7.265 ± 0.317 | 1 | 7.469 ± 0.404 | 1 | +0.204, p 0.1117 |
| T30 | 6.151 ± 0.394 | 6 | 6.270 ± 0.147 | 5 | +0.118, p 0.5245 |
| T50 | 4.785 ± 0.875 | 10 | 4.628 ± 1.002 | 11 | -0.157, p 0.3741 |
| NRc | 6.185 ± 0.160 | 4 | 7.178 ± 0.364 | 2 | +0.993, p 0.0027 |
| P30 | 4.433 ± 0.761 | 12 | 4.654 ± 0.449 | 10 | +0.221, p 0.3009 |
| Nf | 6.611 ± 0.296 | 2 | 6.437 ± 0.379 | 3 | -0.174, p 0.1909 |
| Nc | 6.166 ± 0.170 | 5 | 5.568 ± 0.325 | 6 | -0.598, p 0.0060 |
| Ps30 | 4.562 ± 0.753 | 11 | 4.757 ± 0.462 | 9 | +0.195, p 0.3380 |
| phi | 3.733 ± 0.529 | 14 | 3.168 ± 0.920 | 14 | -0.565, p 0.0612 |
| NRf | 6.451 ± 0.310 | 3 | 6.271 ± 0.409 | 4 | -0.180, p 0.1971 |
| BPR | 5.577 ± 0.292 | 8 | 5.416 ± 0.326 | 8 | -0.160, p 0.1999 |
| htBleed | 5.084 ± 0.155 | 9 | 4.553 ± 0.377 | 12 | -0.531, p 0.0077 |
| W31 | 6.062 ± 0.331 | 7 | 5.505 ± 0.322 | 7 | -0.556, p 0.0046 |
| W32 | 3.873 ± 0.470 | 13 | 3.659 ± 0.478 | 13 | -0.214, p 0.0647 |

Sum over the fourteen: common 76.938 ± 1.461, check 75.534 ± 2.119.

## default, common against check: walks, mean size per sensor over the 100 test windows (score), mean over 5 and 5 seeds

Spearman over the 14 shared sensors: sets' means 0.974; same seed 0.942 (lowest 0.886); within common 0.926 (lowest 0.833); within check 0.932 (lowest 0.837).

| Sensor | common | rank | check | rank | check minus common, p |
|---|---|---|---|---|---|
| T24 | 0.312 ± 0.013 | 1 | 0.317 ± 0.022 | 1 | +0.005, p 0.3246 |
| T30 | 0.183 ± 0.024 | 5 | 0.175 ± 0.020 | 5 | -0.008, p 0.2307 |
| T50 | 0.130 ± 0.027 | 12 | 0.121 ± 0.027 | 12 | -0.009, p 0.0052 |
| NRc | 0.162 ± 0.017 | 8 | 0.173 ± 0.018 | 6 | +0.012, p 0.0113 |
| P30 | 0.142 ± 0.026 | 11 | 0.138 ± 0.017 | 10 | -0.003, p 0.6812 |
| Nf | 0.307 ± 0.017 | 2 | 0.295 ± 0.016 | 2 | -0.012, p 0.0201 |
| Nc | 0.163 ± 0.017 | 7 | 0.142 ± 0.015 | 9 | -0.021, p 0.0008 |
| Ps30 | 0.147 ± 0.024 | 9 | 0.144 ± 0.016 | 8 | -0.004, p 0.6410 |
| phi | 0.110 ± 0.021 | 13 | 0.112 ± 0.021 | 13 | +0.002, p 0.8411 |
| NRf | 0.304 ± 0.018 | 3 | 0.290 ± 0.016 | 3 | -0.014, p 0.0220 |
| BPR | 0.264 ± 0.013 | 4 | 0.255 ± 0.011 | 4 | -0.009, p 0.0432 |
| htBleed | 0.143 ± 0.020 | 10 | 0.136 ± 0.020 | 11 | -0.008, p 0.2455 |
| W31 | 0.175 ± 0.029 | 6 | 0.157 ± 0.027 | 7 | -0.017, p 0.0702 |
| W32 | 0.105 ± 0.018 | 14 | 0.090 ± 0.011 | 14 | -0.015, p 0.0148 |

Sum over the fourteen: common 2.647 ± 0.205, check 2.545 ± 0.218.

## lstm, common against check: shap, mean size per sensor over the 100 test windows (cycles), mean over 5 and 5 seeds

Spearman over the 14 shared sensors: sets' means 0.912; same seed 0.608 (lowest 0.138); within common 0.665 (lowest 0.451); within check 0.454 (lowest 0.015).

| Sensor | common | rank | check | rank | check minus common, p |
|---|---|---|---|---|---|
| T24 | 5.702 ± 0.644 | 7 | 5.063 ± 0.405 | 8 | -0.639, p 0.0173 |
| T30 | 1.782 ± 0.338 | 14 | 1.620 ± 0.680 | 14 | -0.162, p 0.6840 |
| T50 | 4.424 ± 0.995 | 8 | 6.113 ± 2.634 | 5 | +1.689, p 0.1377 |
| NRc | 6.759 ± 2.250 | 3 | 5.684 ± 1.999 | 7 | -1.075, p 0.5203 |
| P30 | 6.185 ± 2.275 | 5 | 6.044 ± 2.671 | 6 | -0.141, p 0.9495 |
| Nf | 6.734 ± 1.725 | 4 | 6.673 ± 3.336 | 3 | -0.061, p 0.9635 |
| Nc | 4.240 ± 1.717 | 9 | 3.556 ± 1.464 | 11 | -0.684, p 0.4104 |
| Ps30 | 8.439 ± 1.345 | 1 | 8.999 ± 3.370 | 1 | +0.561, p 0.6753 |
| phi | 5.998 ± 2.171 | 6 | 6.528 ± 1.316 | 4 | +0.530, p 0.6294 |
| NRf | 8.175 ± 1.011 | 2 | 7.302 ± 3.096 | 2 | -0.873, p 0.5840 |
| BPR | 3.564 ± 1.182 | 11 | 3.900 ± 0.814 | 10 | +0.337, p 0.4435 |
| htBleed | 2.817 ± 0.684 | 12 | 3.003 ± 0.215 | 13 | +0.186, p 0.4741 |
| W31 | 3.957 ± 1.047 | 10 | 4.343 ± 0.510 | 9 | +0.386, p 0.5784 |
| W32 | 2.513 ± 0.915 | 13 | 3.121 ± 1.536 | 12 | +0.609, p 0.3497 |

Sum over the fourteen: common 71.289 ± 4.948, check 71.951 ± 5.117.

## lstm, common against check: walks, mean size per sensor over the 100 test windows (score), mean over 5 and 5 seeds

Spearman over the 14 shared sensors: sets' means 0.820; same seed 0.632 (lowest 0.310); within common 0.392 (lowest 0.130); within check 0.372 (lowest 0.086).

| Sensor | common | rank | check | rank | check minus common, p |
|---|---|---|---|---|---|
| T24 | 0.273 ± 0.073 | 5 | 0.221 ± 0.023 | 10 | -0.052, p 0.1848 |
| T30 | 0.112 ± 0.040 | 14 | 0.116 ± 0.035 | 14 | +0.004, p 0.8898 |
| T50 | 0.219 ± 0.059 | 10 | 0.256 ± 0.115 | 5 | +0.037, p 0.4280 |
| NRc | 0.262 ± 0.085 | 7 | 0.241 ± 0.049 | 6 | -0.022, p 0.5078 |
| P30 | 0.289 ± 0.099 | 4 | 0.266 ± 0.065 | 4 | -0.023, p 0.7274 |
| Nf | 0.249 ± 0.082 | 8 | 0.212 ± 0.065 | 11 | -0.037, p 0.3271 |
| Nc | 0.264 ± 0.098 | 6 | 0.227 ± 0.028 | 9 | -0.036, p 0.3996 |
| Ps30 | 0.400 ± 0.086 | 1 | 0.426 ± 0.128 | 1 | +0.027, p 0.6956 |
| phi | 0.303 ± 0.114 | 3 | 0.269 ± 0.087 | 3 | -0.034, p 0.4714 |
| NRf | 0.326 ± 0.058 | 2 | 0.316 ± 0.129 | 2 | -0.009, p 0.8806 |
| BPR | 0.185 ± 0.089 | 11 | 0.237 ± 0.078 | 8 | +0.052, p 0.0132 |
| htBleed | 0.175 ± 0.074 | 12 | 0.176 ± 0.055 | 12 | +0.002, p 0.9048 |
| W31 | 0.223 ± 0.030 | 9 | 0.239 ± 0.026 | 7 | +0.015, p 0.4246 |
| W32 | 0.120 ± 0.046 | 13 | 0.123 ± 0.060 | 13 | +0.004, p 0.9058 |

Sum over the fourteen: common 3.398 ± 0.294, check 3.326 ± 0.227.

