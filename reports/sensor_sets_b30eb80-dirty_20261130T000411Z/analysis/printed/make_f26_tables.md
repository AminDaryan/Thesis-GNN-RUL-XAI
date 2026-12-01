### Configurations

| Configuration | Arguments besides the set, the seeds and the device | Explained |
|---|---|---|
| The default: last reading, Table 3's graph | none | Shapley values, walks, walk measurement |
| Every pair of sensors joined | `--graph complete` | walk measurement |
| Graph drawn from correlations | `--graph correlation` | walk measurement |
| Random graph | `--graph random` | — |
| Rewired graph | `--graph rewired` | — |
| No graph layers | `--spatial none` | — |
| Window summary in place of the last reading | `--temporal window_summary` | walk measurement |
| Convolutional stage (TCN, width 16) | `--temporal tcn --temporal-hidden 16` | Shapley values |
| Recurrent stage (LSTM), best held-back pass | `--temporal lstm` | Shapley values, walks, walk measurement |
| Recurrent stage, every pair joined | `--temporal lstm --graph complete` | — |
| Recurrent stage, graph drawn from correlations | `--temporal lstm --graph correlation` | — |
| Recurrent stage, random graph | `--temporal lstm --graph random` | — |
| Recurrent stage, rewired graph | `--temporal lstm --graph rewired` | — |
| Recurrent stage, no graph layers | `--temporal lstm --spatial none` | — |
| Last reading, the paper's procedure | `--config <copy of config/fd001.yaml, validation_fraction: 0.0>` | — |
| Recurrent stage, the paper's procedure | `--temporal lstm --config <copy of config/fd001.yaml, validation_fraction: 0.0>` | Shapley values, walks, walk measurement |

### Runs

| Configuration | Paper's set | Usual set |
|---|---|---|
| The default: last reading, Table 3's graph | `fd001_physics_row_cap_5seed_varsplit_cfg818b40_b30eb80-dirty_20261130T001357Z` | `fd001_common_physics_row_cap_5seed_varsplit_cfg29b2bf_b30eb80-dirty_20261130T001141Z` |
| Every pair of sensors joined | `fd001_complete_row_cap_5seed_varsplit_cfg7b9a7b_b30eb80-dirty_20261130T001209Z` | `fd001_common_complete_row_cap_5seed_varsplit_cfg5b261d_b30eb80-dirty_20261130T001234Z` |
| Graph drawn from correlations | `fd001_correlation_row_cap_5seed_varsplit_cfgc9dec2_b30eb80-dirty_20261130T001815Z` | `fd001_common_correlation_row_cap_5seed_varsplit_cfgef624b_b30eb80-dirty_20261130T001819Z` |
| Random graph | `fd001_random_row_cap_5seed_varsplit_cfg625b2f_b30eb80-dirty_20261130T002059Z` | `fd001_common_random_row_cap_5seed_varsplit_cfgb34115_b30eb80-dirty_20261130T002514Z` |
| Rewired graph | `fd001_rewired_row_cap_5seed_varsplit_cfg7c2f65_b30eb80-dirty_20261130T003012Z` | `fd001_common_rewired_row_cap_5seed_varsplit_cfg8dcc45_b30eb80-dirty_20261130T002810Z` |
| No graph layers | `fd001_physics_row_cap_5seed_varsplit_nogcn_cfg818b40_b30eb80-dirty_20261130T002339Z` | `fd001_common_physics_row_cap_5seed_varsplit_nogcn_cfg29b2bf_b30eb80-dirty_20261130T002556Z` |
| Window summary in place of the last reading | `fd001_physics_row_cap_5seed_varsplit_window_summary_cfg818b40_b30eb80-dirty_20261130T003137Z` | `fd001_common_physics_row_cap_5seed_varsplit_window_summary_cfg29b2bf_b30eb80-dirty_20261130T003045Z` |
| Convolutional stage (TCN, width 16) | `fd001_physics_row_cap_5seed_varsplit_tcn16k2l4_cfg818b40_b30eb80-dirty_20261130T102633Z` | `fd001_common_physics_row_cap_5seed_varsplit_tcn16k2l4_cfg29b2bf_b30eb80-dirty_20261130T103439Z` |
| Recurrent stage (LSTM), best held-back pass | `fd001_physics_row_cap_5seed_varsplit_lstm32_cfg818b40_b30eb80-dirty_20261130T013917Z` | `fd001_common_physics_row_cap_5seed_varsplit_lstm32_cfg29b2bf_b30eb80-dirty_20261130T013623Z` |
| Recurrent stage, every pair joined | `fd001_complete_row_cap_5seed_varsplit_lstm32_cfg7b9a7b_b30eb80-dirty_20261130T104125Z` | `fd001_common_complete_row_cap_5seed_varsplit_lstm32_cfg5b261d_b30eb80-dirty_20261130T104715Z` |
| Recurrent stage, graph drawn from correlations | `fd001_correlation_row_cap_5seed_varsplit_lstm32_cfgc9dec2_b30eb80-dirty_20261130T112652Z` | `fd001_common_correlation_row_cap_5seed_varsplit_lstm32_cfgef624b_b30eb80-dirty_20261130T130242Z` |
| Recurrent stage, random graph | `fd001_random_row_cap_5seed_varsplit_lstm32_cfg625b2f_b30eb80-dirty_20261130T131251Z` | `fd001_common_random_row_cap_5seed_varsplit_lstm32_cfgb34115_b30eb80-dirty_20261130T131400Z` |
| Recurrent stage, rewired graph | `fd001_rewired_row_cap_5seed_varsplit_lstm32_cfg7c2f65_b30eb80-dirty_20261130T134450Z` | `fd001_common_rewired_row_cap_5seed_varsplit_lstm32_cfg8dcc45_b30eb80-dirty_20261130T140237Z` |
| Recurrent stage, no graph layers | `fd001_physics_row_cap_5seed_varsplit_lstm32_nogcn_cfg818b40_b30eb80-dirty_20261130T015702Z` | `fd001_common_physics_row_cap_5seed_varsplit_lstm32_nogcn_cfg29b2bf_b30eb80-dirty_20261130T020043Z` |
| Last reading, the paper's procedure | `fd001_physics_row_cap_5seed_nosplit_cfg2c9b5b_b30eb80-dirty_20261130T010801Z` | `fd001_common_physics_row_cap_5seed_nosplit_cfg4f4a8a_b30eb80-dirty_20261130T011019Z` |
| Recurrent stage, the paper's procedure | `fd001_physics_row_cap_5seed_nosplit_lstm32_cfg2c9b5b_b30eb80-dirty_20261130T162644Z` | `fd001_common_physics_row_cap_5seed_nosplit_lstm32_cfg4f4a8a_b30eb80-dirty_20261130T163226Z` |
| Window summary in place of the last reading, seeds 47 to 66 | `fd001_physics_row_cap_20seed_varsplit_window_summary_cfg9ccad4_b30eb80-dirty_20261130T105002Z` | `fd001_common_physics_row_cap_20seed_varsplit_window_summary_cfg2ed5c7_b30eb80-dirty_20261130T105009Z` |
| Recurrent stage, the paper's procedure, seeds 47 to 51 | `fd001_physics_row_cap_5seed_nosplit_lstm32_cfg7c0ba5_b30eb80-dirty_20261201T010739Z` | `fd001_common_physics_row_cap_5seed_nosplit_lstm32_cfgf5e753_b30eb80-dirty_20261201T010721Z` |
| Recurrent stage, the paper's procedure, seeds 52 to 56 | `fd001_physics_row_cap_5seed_nosplit_lstm32_cfg419bdc_b30eb80-dirty_20261201T010707Z` | `fd001_common_physics_row_cap_5seed_nosplit_lstm32_cfgce388e_b30eb80-dirty_20261201T010344Z` |
| Recurrent stage, the paper's procedure, seeds 57 to 61 | `fd001_physics_row_cap_5seed_nosplit_lstm32_cfg6bdae7_b30eb80-dirty_20261201T010628Z` | `fd001_common_physics_row_cap_5seed_nosplit_lstm32_cfge59d36_b30eb80-dirty_20261201T010900Z` |
| Recurrent stage, the paper's procedure, seeds 62 to 66 | `fd001_physics_row_cap_5seed_nosplit_lstm32_cfgfe89f0_b30eb80-dirty_20261201T010456Z` | `fd001_common_physics_row_cap_5seed_nosplit_lstm32_cfg30b71d_b30eb80-dirty_20261201T010446Z` |
| The default: last reading, Table 3's graph, `NRc` also joined to `T24` | — | `fd001_common_nrct24_physics_row_cap_5seed_varsplit_cfg9d9aba_b30eb80-dirty_20261130T132319Z` |
| Recurrent stage (LSTM), best held-back pass, `NRc` also joined to `T24` | — | `fd001_common_nrct24_physics_row_cap_5seed_varsplit_lstm32_cfg9d9aba_b30eb80-dirty_20261130T141341Z` |

### Test RMSE

| Configuration | Paper's set | Usual set | Usual minus paper | 95 % interval | Seeds with the usual set lower | p | d_z | Resampled engines, 95 % |
|---|---|---|---|---|---|---|---|---|
| The default: last reading, Table 3's graph | 16.604 ± 0.289 | 16.412 ± 0.603 | −0.192 | −0.857 to +0.473 | 4 of 5 | 0.468 | −0.36 | −0.94 to +0.49 |
| Every pair of sensors joined | 19.281 ± 0.432 | 19.337 ± 0.251 | +0.056 | −0.443 to +0.555 | 3 of 5 | 0.771 | +0.14 | −1.74 to +1.75 |
| Graph drawn from correlations | 16.593 ± 0.368 | 17.507 ± 0.495 | +0.913 | +0.638 to +1.189 | 0 of 5 | 0.00077 | +4.12 | +0.10 to +1.76 |
| Random graph | 16.662 ± 0.851 | 16.786 ± 0.711 | +0.123 | −1.156 to +1.402 | 1 of 5 | 0.802 | +0.12 | −0.42 to +0.66 |
| Rewired graph | 16.755 ± 0.623 | 16.965 ± 0.911 | +0.209 | −0.610 to +1.029 | 2 of 5 | 0.517 | +0.32 | −0.59 to +0.92 |
| No graph layers | 16.720 ± 0.487 | 16.774 ± 0.345 | +0.055 | −0.398 to +0.507 | 4 of 5 | 0.755 | +0.15 | −0.25 to +0.34 |
| Window summary in place of the last reading | 13.694 ± 0.549 | 12.851 ± 0.312 | −0.843 | −1.635 to −0.051 | 5 of 5 | 0.042 | −1.32 | −2.76 to +0.80 |
| Convolutional stage (TCN, width 16) | 12.692 ± 0.414 | 12.744 ± 0.363 | +0.052 | −0.331 to +0.434 | 3 of 5 | 0.727 | +0.17 | −0.76 to +0.85 |
| Recurrent stage (LSTM), best held-back pass | 13.391 ± 0.715 | 13.455 ± 0.670 | +0.064 | −1.049 to +1.178 | 2 of 5 | 0.88 | +0.07 | −0.76 to +0.87 |
| Recurrent stage, every pair joined | 13.353 ± 0.637 | 13.700 ± 0.570 | +0.347 | −0.090 to +0.783 | 0 of 5 | 0.092 | +0.99 | −0.33 to +1.00 |
| Recurrent stage, graph drawn from correlations | 13.552 ± 1.165 | 13.899 ± 0.763 | +0.346 | −0.767 to +1.460 | 2 of 5 | 0.437 | +0.39 | −0.56 to +1.19 |
| Recurrent stage, random graph | 13.808 ± 0.624 | 13.533 ± 0.972 | −0.275 | −1.130 to +0.581 | 4 of 5 | 0.423 | −0.40 | −0.87 to +0.32 |
| Recurrent stage, rewired graph | 13.721 ± 0.240 | 13.959 ± 0.821 | +0.238 | −0.864 to +1.341 | 1 of 5 | 0.581 | +0.27 | −0.56 to +1.00 |
| Recurrent stage, no graph layers | 13.131 ± 0.500 | 13.269 ± 0.317 | +0.138 | −0.630 to +0.905 | 3 of 5 | 0.644 | +0.22 | −0.42 to +0.70 |
| Last reading, the paper's procedure | 16.799 ± 0.118 | 16.856 ± 0.224 | +0.056 | −0.235 to +0.348 | 2 of 5 | 0.619 | +0.24 | −1.24 to +1.35 |
| Recurrent stage, the paper's procedure | 16.473 ± 0.809 | 15.179 ± 1.414 | −1.294 | −2.653 to +0.066 | 4 of 5 | 0.057 | −1.18 | −3.03 to +0.38 |

### Replication

| Seeds | Paper's set | Usual set | Usual minus paper | 95 % interval | Seeds with the usual set lower | p | d_z | Resampled engines, 95 % |
|---|---|---|---|---|---|---|---|---|
| 47 to 66 | 13.339 ± 0.326 | 12.748 ± 0.269 | −0.591 | −0.768 to −0.415 | 20 of 20 | 0.0000011 | −1.57 | −1.95 to +0.67 |

### Second replication

| Seeds | Paper's set | Usual set | Usual minus paper | 95 % interval | Seeds with the usual set lower | p | d_z | Resampled engines, 95 % |
|---|---|---|---|---|---|---|---|---|
| 47 to 66 | 15.727 ± 0.964 | 15.407 ± 0.625 | −0.320 | −0.818 to +0.178 | 14 of 20 | 0.195 | −0.30 | −1.54 to +0.85 |

### Other measures

| Configuration | NASA score | R² | ASUE | Held-back RMSE |
|---|---|---|---|---|
| The default: last reading, Table 3's graph | +44.8 (p 0.567) | +0.004 (p 0.487) | +0.174 (p 0.469) | −1.138 (p 0.0098) |
| Every pair of sensors joined | +558.9 (p 0.00022) | −0.001 (p 0.78) | −1.406 (p 0.00047) | −1.111 (p 0.059) |
| Graph drawn from correlations | +575.8 (p 0.0017) | −0.019 (p 0.0010) | +0.671 (p 0.179) | +0.172 (p 0.067) |
| Random graph | −21.7 (p 0.708) | −0.002 (p 0.811) | +0.099 (p 0.867) | +0.053 (p 0.799) |
| Rewired graph | +73.9 (p 0.241) | −0.005 (p 0.491) | −0.952 (p 0.011) | +0.099 (p 0.759) |
| No graph layers | +22.4 (p 0.5) | −0.001 (p 0.764) | +0.053 (p 0.843) | −0.080 (p 0.012) |
| Window summary in place of the last reading | −91.2 (p 0.023) | +0.014 (p 0.045) | −0.106 (p 0.772) | −1.208 (p 0.0044) |
| Convolutional stage (TCN, width 16) | −21.3 (p 0.271) | −0.001 (p 0.73) | +0.678 (p 0.132) | −0.172 (p 0.396) |
| Recurrent stage (LSTM), best held-back pass | −14.5 (p 0.72) | −0.001 (p 0.883) | +0.008 (p 0.993) | −0.182 (p 0.512) |
| Recurrent stage, every pair joined | +32.3 (p 0.183) | −0.006 (p 0.094) | −0.040 (p 0.937) | −0.181 (p 0.356) |
| Recurrent stage, graph drawn from correlations | +41.4 (p 0.171) | −0.006 (p 0.463) | −0.497 (p 0.667) | +0.079 (p 0.891) |
| Recurrent stage, random graph | −41.9 (p 0.178) | +0.004 (p 0.461) | −0.180 (p 0.78) | −0.140 (p 0.581) |
| Recurrent stage, rewired graph | −1.2 (p 0.978) | −0.004 (p 0.548) | +0.489 (p 0.574) | +0.165 (p 0.523) |
| Recurrent stage, no graph layers | +27.1 (p 0.229) | −0.002 (p 0.652) | +0.059 (p 0.886) | −0.048 (p 0.562) |
| Last reading, the paper's procedure | +207.9 (p 0.00060) | −0.001 (p 0.613) | +0.939 (p 0.017) | — (none held back) |
| Recurrent stage, the paper's procedure | −97.8 (p 0.526) | +0.025 (p 0.053) | −0.525 (p 0.564) | — (none held back) |

### Ablations

| Change | Against | With the paper's set | With the usual set | Usual minus paper | 95 % interval | p | Resampled engines, 95 % |
|---|---|---|---|---|---|---|---|
| Every pair of sensors joined | the default | +2.677 (p 0.000040) | +2.925 (p 0.00011) | +0.248 | −0.530 to +1.026 | 0.426 | −1.33 to +1.76 |
| Graph drawn from correlations | the default | −0.011 (p 0.963) | +1.095 (p 0.0079) | +1.106 | +0.604 to +1.607 | 0.00360 | +0.24 to +2.03 |
| Random graph | the default | +0.058 (p 0.895) | +0.374 (p 0.539) | +0.315 | −1.513 to +2.144 | 0.657 | −0.42 to +1.08 |
| Rewired graph | the default | +0.151 (p 0.605) | +0.553 (p 0.148) | +0.402 | −0.645 to +1.448 | 0.347 | −0.64 to +1.41 |
| No graph layers | the default | +0.116 (p 0.565) | +0.362 (p 0.259) | +0.247 | −0.640 to +1.133 | 0.483 | −0.39 to +0.94 |
| Window summary in place of the last reading | the default | −2.910 (p 0.00046) | −3.561 (p 0.000019) | −0.651 | −1.563 to +0.261 | 0.119 | −2.64 to +1.13 |
| Convolutional stage (TCN, width 16) | the default | −3.912 (p 0.000018) | −3.668 (p 0.00073) | +0.244 | −0.469 to +0.956 | 0.396 | −0.84 to +1.38 |
| Recurrent stage (LSTM), best held-back pass | the default | −3.213 (p 0.0010) | −2.957 (p 0.0044) | +0.256 | −1.193 to +1.706 | 0.649 | −0.88 to +1.42 |
| Recurrent stage, every pair joined | the recurrent stage | −0.038 (p 0.878) | +0.245 (p 0.254) | +0.283 | −0.438 to +1.003 | 0.337 | −0.62 to +1.24 |
| Recurrent stage, graph drawn from correlations | the recurrent stage | +0.162 (p 0.71) | +0.444 (p 0.277) | +0.282 | −0.957 to +1.522 | 0.562 | −0.69 to +1.25 |
| Recurrent stage, random graph | the recurrent stage | +0.417 (p 0.419) | +0.078 (p 0.821) | −0.339 | −1.142 to +0.464 | 0.306 | −1.19 to +0.52 |
| Recurrent stage, rewired graph | the recurrent stage | +0.330 (p 0.424) | +0.504 (p 0.151) | +0.174 | −1.062 to +1.410 | 0.716 | −0.65 to +1.07 |
| Recurrent stage, no graph layers | the recurrent stage | −0.259 (p 0.302) | −0.186 (p 0.647) | +0.074 | −0.486 to +0.633 | 0.733 | −0.76 to +0.91 |
| Recurrent stage, the paper's procedure | the last reading, the paper's procedure | −0.326 (p 0.407) | −1.677 (p 0.041) | −1.350 | −2.458 to −0.242 | 0.0277 | −3.33 to +0.61 |

### Wiring

| Configuration | Compared with | That run | `NRc` also joined to `T24` | Difference | Seeds with the check lower | p | Resampled engines, 95 % |
|---|---|---|---|---|---|---|---|
| The default: last reading, Table 3's graph | the usual set, first wiring | 16.412 ± 0.603 | 16.609 ± 0.653 | +0.197 | 2 of 5 | 0.302 | −0.09 to +0.51 |
| The default: last reading, Table 3's graph | the paper's set | 16.604 ± 0.289 | 16.609 ± 0.653 | +0.005 | 3 of 5 | 0.989 | — |
| Recurrent stage (LSTM), best held-back pass | the usual set, first wiring | 13.455 ± 0.670 | 13.531 ± 0.704 | +0.076 | 1 of 5 | 0.838 | −0.45 to +0.62 |
| Recurrent stage (LSTM), best held-back pass | the paper's set | 13.391 ± 0.715 | 13.531 ± 0.704 | +0.140 | 2 of 5 | 0.657 | — |

### Walks

| Measure | The default: last reading, Table 3's graph | Every pair of sensors joined | Graph drawn from correlations | Window summary in place of the last reading | Recurrent stage (LSTM), best held-back pass | Recurrent stage, the paper's procedure |
|---|---|---|---|---|---|---|
| Share of the walks' size that never leaves its starting sensor's group | 0.061 → 0.112 (p 0.0057) | 1.000 → 1.000 (p —) | 0.118 → 0.069 (p 0.025) | 0.170 → 0.179 (p 0.586) | 0.165 → 0.144 (p 0.259) | 0.133 → 0.124 (p 0.5) |
| Share of the score left in the dense layers' constant | 0.504 → 0.519 (p 0.219) | 0.539 → 0.484 (p 0.065) | 0.353 → 0.450 (p 0.0030) | 0.560 → 0.595 (p 0.139) | 0.121 → 0.121 (p 0.998) | 0.478 → 0.473 (p 0.956) |
| Walk sizes added up, over the size of their sum | 8.182 → 4.188 (p 0.042) | 3.610 → 3.421 (p 0.00028) | 7.578 → 10.531 (p 0.079) | 2.977 → 2.467 (p 0.066) | 2.237 → 1.984 (p 0.084) | 4.919 → 4.529 (p 0.643) |
| Ranking of connections, the authors' setting against gradients times inputs | 0.874 → 0.952 (p 0.032) | 1.000 → 1.000 (p —) | 0.927 → 0.971 (p 0.052) | 0.960 → 0.920 (p 0.019) | 0.958 → 0.991 (p 0.234) | 0.947 → 0.939 (p 0.696) |
| Ranking of connections by flow against removing each | −0.199 → 0.621 (p 0.00024) | 0.254 → 0.424 (p 0.00040) | 0.604 → 0.230 (p 0.0014) | 0.135 → 0.705 (p 0.017) | 0.351 → 0.497 (p 0.000087) | 0.632 → 0.628 (p 0.967) |
| Adding sensors in the walks' order (higher is better) | 1.429 → 1.481 (p 0.217) | 1.268 → 1.135 (p 0.0012) | 1.883 → 1.863 (p 0.809) | 2.239 → 1.888 (p 0.125) | 0.924 → 0.924 (p 0.996) | 2.205 → 1.925 (p 0.073) |
| Removing sensors in the walks' order (lower is better) | 0.662 → 0.438 (p 0.0085) | 0.731 → 0.738 (p 0.589) | 0.363 → 0.416 (p 0.079) | 0.705 → 0.564 (p 0.019) | 0.803 → 0.885 (p 0.171) | 1.016 → 0.988 (p 0.752) |

### Walk family

40 of 42 measurements defined; bar 0.05 / 40 = 0.00125. Below it:

- The default: last reading, Table 3's graph: Ranking of connections by flow against removing each, −0.199 → 0.621, p 0.00024
- Every pair of sensors joined: Walk sizes added up, over the size of their sum, 3.610 → 3.421, p 0.00028
- Every pair of sensors joined: Ranking of connections by flow against removing each, 0.254 → 0.424, p 0.00040
- Every pair of sensors joined: Adding sensors in the walks' order (higher is better), 1.268 → 1.135, p 0.0012
- Recurrent stage (LSTM), best held-back pass: Ranking of connections by flow against removing each, 0.351 → 0.497, p 0.000087

### Flow against removal, shared connections

| Network | Compared | Connections | First | Second | Second minus first | p |
|---|---|---|---|---|---|---|
| The default: last reading, Table 3's graph | paper's set against usual set | 37 | −0.052 ± 0.141 | 0.641 ± 0.104 | +0.693 | 0.00043 |
| Window summary in place of the last reading | paper's set against usual set | 37 | 0.297 ± 0.268 | 0.758 ± 0.035 | +0.461 | 0.019 |
| Graph drawn from correlations | paper's set against usual set | 41 | 0.604 ± 0.047 | 0.298 ± 0.078 | −0.306 | 0.0038 |
| Every pair of sensors joined | paper's set against usual set | 78 | 0.276 ± 0.018 | 0.460 ± 0.037 | +0.184 | 0.00097 |
| Recurrent stage (LSTM), best held-back pass | paper's set against usual set | 37 | 0.403 ± 0.135 | 0.509 ± 0.149 | +0.106 | 0.033 |
| Recurrent stage, the paper's procedure | paper's set against usual set | 37 | 0.687 ± 0.126 | 0.655 ± 0.149 | −0.033 | 0.543 |
| The default: last reading, Table 3's graph | usual set against NRc also joined to T24 | 46 | 0.621 ± 0.136 | 0.516 ± 0.099 | −0.105 | 0.048 |
| Recurrent stage (LSTM), best held-back pass | usual set against NRc also joined to T24 | 46 | 0.497 ± 0.145 | 0.461 ± 0.195 | −0.036 | 0.792 |

### Agreement

| Network | Compared | Ranking of | Items | Same seed, one run of each | Two seeds, within the first | Two seeds, within the second |
|---|---|---|---|---|---|---|
| The default: last reading, Table 3's graph | paper's set against usual set | Shapley values, per sensor | 13 | 0.719 (lowest 0.582) | 0.889 (lowest 0.714) | 0.875 (lowest 0.758) |
| The default: last reading, Table 3's graph | paper's set against usual set | Walks' starting sensors | 13 | 0.511 (lowest 0.198) | 0.755 (lowest 0.412) | 0.923 (lowest 0.819) |
| The default: last reading, Table 3's graph | paper's set against usual set | Flow along each connection | 37 | 0.807 (lowest 0.672) | 0.842 (lowest 0.627) | 0.888 (lowest 0.791) |
| Every pair of sensors joined | paper's set against usual set | Flow along each connection | 78 | 0.936 (lowest 0.908) | 0.989 (lowest 0.977) | 0.994 (lowest 0.989) |
| Graph drawn from correlations | paper's set against usual set | Flow along each connection | 41 | 0.748 (lowest 0.640) | 0.882 (lowest 0.765) | 0.832 (lowest 0.624) |
| Window summary in place of the last reading | paper's set against usual set | Flow along each connection | 37 | 0.887 (lowest 0.823) | 0.906 (lowest 0.748) | 0.931 (lowest 0.845) |
| Convolutional stage (TCN, width 16) | paper's set against usual set | Shapley values, per sensor | 13 | 0.663 (lowest 0.555) | 0.748 (lowest 0.484) | 0.638 (lowest 0.374) |
| Recurrent stage (LSTM), best held-back pass | paper's set against usual set | Shapley values, per sensor | 13 | 0.571 (lowest 0.352) | 0.561 (lowest 0.159) | 0.723 (lowest 0.456) |
| Recurrent stage (LSTM), best held-back pass | paper's set against usual set | Walks' starting sensors | 13 | 0.636 (lowest 0.478) | 0.603 (lowest 0.324) | 0.452 (lowest 0.121) |
| Recurrent stage (LSTM), best held-back pass | paper's set against usual set | Flow along each connection | 37 | 0.459 (lowest −0.023) | 0.457 (lowest 0.025) | 0.437 (lowest 0.231) |
| Recurrent stage, the paper's procedure | paper's set against usual set | Shapley values, per sensor | 13 | 0.584 (lowest 0.148) | 0.770 (lowest 0.571) | 0.703 (lowest 0.357) |
| Recurrent stage, the paper's procedure | paper's set against usual set | Walks' starting sensors | 13 | 0.401 (lowest −0.099) | 0.499 (lowest 0.187) | 0.338 (lowest 0.082) |
| Recurrent stage, the paper's procedure | paper's set against usual set | Flow along each connection | 37 | 0.717 (lowest 0.567) | 0.635 (lowest 0.287) | 0.615 (lowest 0.317) |
| The default: last reading, Table 3's graph | usual set against usual set, NRc also joined to T24 | Shapley values, per sensor | 14 | 0.892 (lowest 0.780) | 0.867 (lowest 0.754) | 0.902 (lowest 0.763) |
| The default: last reading, Table 3's graph | usual set against usual set, NRc also joined to T24 | Walks' starting sensors | 14 | 0.942 (lowest 0.886) | 0.926 (lowest 0.833) | 0.932 (lowest 0.837) |
| The default: last reading, Table 3's graph | usual set against usual set, NRc also joined to T24 | Flow along each connection | 46 | 0.943 (lowest 0.900) | 0.870 (lowest 0.754) | 0.837 (lowest 0.650) |
| Recurrent stage (LSTM), best held-back pass | usual set against usual set, NRc also joined to T24 | Shapley values, per sensor | 14 | 0.608 (lowest 0.138) | 0.665 (lowest 0.451) | 0.454 (lowest 0.015) |
| Recurrent stage (LSTM), best held-back pass | usual set against usual set, NRc also joined to T24 | Walks' starting sensors | 14 | 0.632 (lowest 0.310) | 0.392 (lowest 0.130) | 0.372 (lowest 0.086) |
| Recurrent stage (LSTM), best held-back pass | usual set against usual set, NRc also joined to T24 | Flow along each connection | 46 | 0.678 (lowest 0.510) | 0.381 (lowest 0.135) | 0.240 (lowest −0.029) |

### Group flows

| Network | Compared | Flow | Weights | First | Second | Second minus first | p |
|---|---|---|---|---|---|---|---|
| The default: last reading, Table 3's graph | paper's set against usual set | inside the fan's sensors | trained | 0.245 ± 0.053 | 0.365 ± 0.021 | +0.121 | 0.018 |
| The default: last reading, Table 3's graph | paper's set against usual set | inside the fan's sensors | untrained | 0.390 ± 0.064 | 0.277 ± 0.096 | −0.113 | 0.027 |
| The default: last reading, Table 3's graph | paper's set against usual set | inside the core's sensors | trained | 0.013 ± 0.002 | 0.025 ± 0.005 | +0.013 | 0.0069 |
| The default: last reading, Table 3's graph | paper's set against usual set | inside the core's sensors | untrained | 0.010 ± 0.003 | 0.036 ± 0.009 | +0.026 | 0.0042 |
| The default: last reading, Table 3's graph | paper's set against usual set | between T24 and the fan's sensors | trained | 0.110 ± 0.034 | 0.184 ± 0.036 | +0.073 | 0.0055 |
| The default: last reading, Table 3's graph | paper's set against usual set | between T24 and the fan's sensors | untrained | 0.189 ± 0.062 | 0.206 ± 0.037 | +0.017 | 0.479 |
| Window summary in place of the last reading | paper's set against usual set | inside the fan's sensors | trained | 0.429 ± 0.027 | 0.410 ± 0.018 | −0.019 | 0.069 |
| Window summary in place of the last reading | paper's set against usual set | inside the fan's sensors | untrained | 0.347 ± 0.045 | 0.286 ± 0.032 | −0.061 | 0.0072 |
| Window summary in place of the last reading | paper's set against usual set | inside the core's sensors | trained | 0.010 ± 0.001 | 0.024 ± 0.003 | +0.013 | 0.00017 |
| Window summary in place of the last reading | paper's set against usual set | inside the core's sensors | untrained | 0.011 ± 0.004 | 0.029 ± 0.013 | +0.017 | 0.02 |
| Window summary in place of the last reading | paper's set against usual set | between T24 and the fan's sensors | trained | 0.205 ± 0.011 | 0.252 ± 0.011 | +0.047 | 0.00022 |
| Window summary in place of the last reading | paper's set against usual set | between T24 and the fan's sensors | untrained | 0.205 ± 0.066 | 0.222 ± 0.051 | +0.018 | 0.278 |
| Recurrent stage (LSTM), best held-back pass | paper's set against usual set | inside the fan's sensors | trained | 0.174 ± 0.030 | 0.151 ± 0.013 | −0.023 | 0.171 |
| Recurrent stage (LSTM), best held-back pass | paper's set against usual set | inside the fan's sensors | untrained | 0.265 ± 0.089 | 0.141 ± 0.118 | −0.124 | 0.093 |
| Recurrent stage (LSTM), best held-back pass | paper's set against usual set | inside the core's sensors | trained | 0.024 ± 0.003 | 0.052 ± 0.006 | +0.028 | 0.0015 |
| Recurrent stage (LSTM), best held-back pass | paper's set against usual set | inside the core's sensors | untrained | 0.030 ± 0.005 | 0.072 ± 0.032 | +0.042 | 0.039 |
| Recurrent stage (LSTM), best held-back pass | paper's set against usual set | between T24 and the fan's sensors | trained | 0.095 ± 0.029 | 0.114 ± 0.026 | +0.020 | 0.158 |
| Recurrent stage (LSTM), best held-back pass | paper's set against usual set | between T24 and the fan's sensors | untrained | 0.099 ± 0.033 | 0.096 ± 0.031 | −0.004 | 0.852 |
| Recurrent stage, the paper's procedure | paper's set against usual set | inside the fan's sensors | trained | 0.214 ± 0.010 | 0.170 ± 0.041 | −0.044 | 0.083 |
| Recurrent stage, the paper's procedure | paper's set against usual set | inside the fan's sensors | untrained | 0.265 ± 0.089 | 0.141 ± 0.118 | −0.124 | 0.093 |
| Recurrent stage, the paper's procedure | paper's set against usual set | inside the core's sensors | trained | 0.018 ± 0.002 | 0.049 ± 0.007 | +0.030 | 0.0011 |
| Recurrent stage, the paper's procedure | paper's set against usual set | inside the core's sensors | untrained | 0.030 ± 0.005 | 0.072 ± 0.032 | +0.042 | 0.039 |
| Recurrent stage, the paper's procedure | paper's set against usual set | between T24 and the fan's sensors | trained | 0.114 ± 0.019 | 0.123 ± 0.040 | +0.009 | 0.619 |
| Recurrent stage, the paper's procedure | paper's set against usual set | between T24 and the fan's sensors | untrained | 0.100 ± 0.033 | 0.096 ± 0.031 | −0.004 | 0.851 |
| The default: last reading, Table 3's graph | usual set against NRc also joined to T24 | inside the fan's sensors | trained | 0.365 ± 0.021 | 0.327 ± 0.047 | −0.038 | 0.115 |
| The default: last reading, Table 3's graph | usual set against NRc also joined to T24 | inside the fan's sensors | untrained | 0.277 ± 0.096 | 0.277 ± 0.094 | −0.000 | 0.975 |
| The default: last reading, Table 3's graph | usual set against NRc also joined to T24 | inside the core's sensors | trained | 0.025 ± 0.005 | 0.024 ± 0.004 | −0.001 | 0.256 |
| The default: last reading, Table 3's graph | usual set against NRc also joined to T24 | inside the core's sensors | untrained | 0.036 ± 0.009 | 0.036 ± 0.008 | −0.000 | 0.679 |
| The default: last reading, Table 3's graph | usual set against NRc also joined to T24 | between T24 and the fan's sensors | trained | 0.184 ± 0.036 | 0.192 ± 0.021 | +0.008 | 0.374 |
| The default: last reading, Table 3's graph | usual set against NRc also joined to T24 | between T24 and the fan's sensors | untrained | 0.206 ± 0.037 | 0.182 ± 0.038 | −0.024 | 0.0077 |
| Recurrent stage (LSTM), best held-back pass | usual set against NRc also joined to T24 | inside the fan's sensors | trained | 0.151 ± 0.013 | 0.154 ± 0.029 | +0.003 | 0.826 |
| Recurrent stage (LSTM), best held-back pass | usual set against NRc also joined to T24 | inside the fan's sensors | untrained | 0.141 ± 0.118 | 0.139 ± 0.118 | −0.002 | 0.631 |
| Recurrent stage (LSTM), best held-back pass | usual set against NRc also joined to T24 | inside the core's sensors | trained | 0.052 ± 0.006 | 0.052 ± 0.005 | +0.000 | 0.896 |
| Recurrent stage (LSTM), best held-back pass | usual set against NRc also joined to T24 | inside the core's sensors | untrained | 0.072 ± 0.032 | 0.069 ± 0.031 | −0.003 | 0.049 |
| Recurrent stage (LSTM), best held-back pass | usual set against NRc also joined to T24 | between T24 and the fan's sensors | trained | 0.114 ± 0.026 | 0.084 ± 0.038 | −0.030 | 0.193 |
| Recurrent stage (LSTM), best held-back pass | usual set against NRc also joined to T24 | between T24 and the fan's sensors | untrained | 0.096 ± 0.031 | 0.088 ± 0.033 | −0.007 | 0.14 |

### Shapley values, default

| Sensor | Paper's set, cycles (rank) | Usual set, cycles (rank) | Usual minus paper's | p |
|---|---|---|---|---|
| `T24` | 8.105 (1) | 7.265 (1) | −0.840 | 0.034 |
| `Nf` | 4.799 (7) | 6.611 (2) | +1.812 | 0.0029 |
| `NRf` | 4.683 (8) | 6.451 (3) | +1.768 | 0.0027 |
| `NRc` | — | 6.185 (4) | — | — |
| `Nc` | 8.099 (2) | 6.166 (5) | −1.933 | 0.0046 |
| `T30` | 6.554 (4) | 6.151 (6) | −0.403 | 0.173 |
| `W31` | 7.092 (3) | 6.062 (7) | −1.030 | 0.016 |
| `BPR` | 4.061 (10) | 5.577 (8) | +1.515 | 0.0024 |
| `htBleed` | 5.827 (6) | 5.084 (9) | −0.743 | 0.013 |
| `T50` | 6.520 (5) | 4.785 (10) | −1.736 | 0.019 |
| `Ps30` | 4.430 (9) | 4.562 (11) | +0.132 | 0.663 |
| `P30` | 3.972 (11) | 4.433 (12) | +0.461 | 0.199 |
| `W32` | 2.919 (13) | 3.873 (13) | +0.955 | 0.03 |
| `phi` | 3.283 (12) | 3.733 (14) | +0.450 | 0.103 |
| `P15` | 1.062 (14) | — | — | — |
| The thirteen shared, added | 70.344 | 70.753 | +0.409 | |
| All fourteen, added | 71.406 | 76.938 | | |

### Shapley values, lstm

| Sensor | Paper's set, cycles (rank) | Usual set, cycles (rank) | Usual minus paper's | p |
|---|---|---|---|---|
| `Ps30` | 6.188 (4) | 8.439 (1) | +2.250 | 0.09 |
| `NRf` | 7.919 (2) | 8.175 (2) | +0.256 | 0.771 |
| `NRc` | — | 6.759 (3) | — | — |
| `Nf` | 5.577 (6) | 6.734 (4) | +1.157 | 0.364 |
| `P30` | 7.396 (3) | 6.185 (5) | −1.211 | 0.227 |
| `phi` | 5.135 (7) | 5.998 (6) | +0.863 | 0.556 |
| `T24` | 5.802 (5) | 5.702 (7) | −0.099 | 0.832 |
| `T50` | 5.002 (8) | 4.424 (8) | −0.578 | 0.481 |
| `Nc` | 9.387 (1) | 4.240 (9) | −5.147 | 0.0030 |
| `W31` | 4.931 (9) | 3.957 (10) | −0.974 | 0.272 |
| `BPR` | 4.222 (10) | 3.564 (11) | −0.659 | 0.565 |
| `htBleed` | 3.265 (11) | 2.817 (12) | −0.448 | 0.346 |
| `W32` | 3.136 (12) | 2.513 (13) | −0.623 | 0.223 |
| `T30` | 2.031 (13) | 1.782 (14) | −0.249 | 0.285 |
| `P15` | 0.560 (14) | — | — | — |
| The thirteen shared, added | 69.991 | 64.529 | −5.461 | |
| All fourteen, added | 70.550 | 71.289 | | |

### Shapley values, tcn16

| Sensor | Paper's set, cycles (rank) | Usual set, cycles (rank) | Usual minus paper's | p |
|---|---|---|---|---|
| `NRc` | — | 10.092 (1) | — | — |
| `NRf` | 8.694 (2) | 8.576 (2) | −0.118 | 0.873 |
| `Ps30` | 6.696 (4) | 7.081 (3) | +0.386 | 0.139 |
| `Nf` | 7.123 (3) | 6.586 (4) | −0.537 | 0.555 |
| `T24` | 6.391 (5) | 6.049 (5) | −0.342 | 0.475 |
| `phi` | 4.843 (7) | 5.499 (6) | +0.656 | 0.012 |
| `T50` | 5.893 (6) | 5.445 (7) | −0.448 | 0.095 |
| `P30` | 3.784 (10) | 3.968 (8) | +0.183 | 0.788 |
| `W31` | 3.511 (11) | 3.846 (9) | +0.336 | 0.473 |
| `htBleed` | 4.734 (8) | 3.815 (10) | −0.919 | 0.074 |
| `BPR` | 3.917 (9) | 3.760 (11) | −0.157 | 0.725 |
| `Nc` | 9.230 (1) | 3.191 (12) | −6.039 | 0.00017 |
| `W32` | 2.139 (12) | 2.349 (13) | +0.210 | 0.355 |
| `T30` | 1.923 (13) | 2.019 (14) | +0.095 | 0.761 |
| `P15` | 0.301 (14) | — | — | — |
| The thirteen shared, added | 68.879 | 62.184 | −6.695 | |
| All fourteen, added | 69.180 | 72.276 | | |

### Shapley values, lstm_paper_procedure

| Sensor | Paper's set, cycles (rank) | Usual set, cycles (rank) | Usual minus paper's | p |
|---|---|---|---|---|
| `P30` | 6.410 (7) | 12.508 (1) | +6.098 | 0.0022 |
| `NRc` | — | 9.763 (2) | — | — |
| `NRf` | 8.913 (1) | 9.253 (3) | +0.339 | 0.812 |
| `phi` | 6.408 (8) | 7.780 (4) | +1.372 | 0.041 |
| `Nc` | 8.757 (2) | 7.163 (5) | −1.594 | 0.118 |
| `T50` | 8.170 (3) | 7.135 (6) | −1.034 | 0.463 |
| `T24` | 7.427 (5) | 6.722 (7) | −0.705 | 0.736 |
| `Nf` | 7.782 (4) | 6.562 (8) | −1.219 | 0.087 |
| `Ps30` | 6.736 (6) | 6.510 (9) | −0.226 | 0.697 |
| `BPR` | 5.360 (9) | 4.941 (10) | −0.419 | 0.467 |
| `W31` | 4.410 (10) | 4.738 (11) | +0.327 | 0.607 |
| `W32` | 3.274 (12) | 4.105 (12) | +0.831 | 0.423 |
| `htBleed` | 3.159 (13) | 3.522 (13) | +0.363 | 0.527 |
| `T30` | 3.492 (11) | 2.557 (14) | −0.935 | 0.288 |
| `P15` | 1.817 (14) | — | — | — |
| The thirteen shared, added | 80.297 | 83.495 | +3.198 | |
| All fourteen, added | 82.114 | 93.257 | | |

### Walk starts, default

| Sensor | Paper's set, score (rank) | Usual set, score (rank) | Usual minus paper's | p |
|---|---|---|---|---|
| `T24` | 0.327 (1) | 0.312 (1) | −0.015 | 0.079 |
| `Nf` | 0.236 (6) | 0.307 (2) | +0.071 | 0.0033 |
| `NRf` | 0.234 (7) | 0.304 (3) | +0.070 | 0.0046 |
| `BPR` | 0.204 (12) | 0.264 (4) | +0.060 | 0.0018 |
| `T30` | 0.280 (2) | 0.183 (5) | −0.097 | 0.0047 |
| `W31` | 0.276 (3) | 0.175 (6) | −0.101 | 0.0033 |
| `Nc` | 0.265 (4) | 0.163 (7) | −0.101 | 0.00082 |
| `NRc` | — | 0.162 (8) | — | — |
| `Ps30` | 0.231 (8) | 0.147 (9) | −0.084 | 0.013 |
| `htBleed` | 0.239 (5) | 0.143 (10) | −0.095 | 0.0045 |
| `P30` | 0.225 (9) | 0.142 (11) | −0.083 | 0.024 |
| `T50` | 0.208 (11) | 0.130 (12) | −0.078 | 0.015 |
| `phi` | 0.212 (10) | 0.110 (13) | −0.102 | 0.014 |
| `W32` | 0.164 (13) | 0.105 (14) | −0.059 | 0.0051 |
| `P15` | 0.077 (14) | — | — | — |
| The thirteen shared, added | 3.098 | 2.485 | −0.613 | |
| All fourteen, added | 3.175 | 2.647 | | |

### Walk starts, lstm

| Sensor | Paper's set, score (rank) | Usual set, score (rank) | Usual minus paper's | p |
|---|---|---|---|---|
| `Ps30` | 0.339 (2) | 0.400 (1) | +0.061 | 0.116 |
| `NRf` | 0.324 (3) | 0.326 (2) | +0.002 | 0.953 |
| `phi` | 0.289 (5) | 0.303 (3) | +0.014 | 0.819 |
| `P30` | 0.289 (4) | 0.289 (4) | −0.000 | 0.992 |
| `T24` | 0.262 (6) | 0.273 (5) | +0.011 | 0.75 |
| `Nc` | 0.468 (1) | 0.264 (6) | −0.205 | 0.016 |
| `NRc` | — | 0.262 (7) | — | — |
| `Nf` | 0.242 (7) | 0.249 (8) | +0.007 | 0.901 |
| `W31` | 0.207 (9) | 0.223 (9) | +0.016 | 0.36 |
| `T50` | 0.196 (10) | 0.219 (10) | +0.023 | 0.61 |
| `BPR` | 0.222 (8) | 0.185 (11) | −0.038 | 0.379 |
| `htBleed` | 0.178 (11) | 0.175 (12) | −0.003 | 0.884 |
| `W32` | 0.127 (12) | 0.120 (13) | −0.007 | 0.176 |
| `T30` | 0.126 (13) | 0.112 (14) | −0.014 | 0.574 |
| `P15` | 0.094 (14) | — | — | — |
| The thirteen shared, added | 3.271 | 3.136 | −0.135 | |
| All fourteen, added | 3.364 | 3.398 | | |

### Walk starts, lstm_paper_procedure

| Sensor | Paper's set, score (rank) | Usual set, score (rank) | Usual minus paper's | p |
|---|---|---|---|---|
| `NRc` | — | 0.536 (1) | — | — |
| `phi` | 0.331 (9) | 0.533 (2) | +0.202 | 0.122 |
| `T24` | 0.471 (3) | 0.400 (3) | −0.071 | 0.309 |
| `P30` | 0.351 (6) | 0.378 (4) | +0.028 | 0.523 |
| `NRf` | 0.437 (4) | 0.369 (5) | −0.068 | 0.402 |
| `T50` | 0.482 (1) | 0.368 (6) | −0.115 | 0.225 |
| `Ps30` | 0.341 (7) | 0.359 (7) | +0.019 | 0.623 |
| `Nf` | 0.435 (5) | 0.342 (8) | −0.093 | 0.135 |
| `BPR` | 0.334 (8) | 0.306 (9) | −0.028 | 0.374 |
| `W31` | 0.313 (10) | 0.303 (10) | −0.010 | 0.883 |
| `htBleed` | 0.283 (11) | 0.257 (11) | −0.027 | 0.773 |
| `W32` | 0.204 (12) | 0.244 (12) | +0.040 | 0.254 |
| `Nc` | 0.481 (2) | 0.229 (13) | −0.251 | 0.016 |
| `T30` | 0.169 (13) | 0.194 (14) | +0.025 | 0.739 |
| `P15` | 0.093 (14) | — | — | — |
| The thirteen shared, added | 4.632 | 4.283 | −0.349 | |
| All fourteen, added | 4.725 | 4.819 | | |

### Shapley values, default, wiring check

| Sensor | Usual set, cycles (rank) | NRc also joined to T24, cycles (rank) | Check minus usual | p |
|---|---|---|---|---|
| `T24` | 7.265 (1) | 7.469 (1) | +0.204 | 0.112 |
| `NRc` | 6.185 (4) | 7.178 (2) | +0.993 | 0.0027 |
| `Nf` | 6.611 (2) | 6.437 (3) | −0.174 | 0.191 |
| `NRf` | 6.451 (3) | 6.271 (4) | −0.180 | 0.197 |
| `T30` | 6.151 (6) | 6.270 (5) | +0.118 | 0.525 |
| `Nc` | 6.166 (5) | 5.568 (6) | −0.598 | 0.0060 |
| `W31` | 6.062 (7) | 5.505 (7) | −0.556 | 0.0046 |
| `BPR` | 5.577 (8) | 5.416 (8) | −0.160 | 0.2 |
| `Ps30` | 4.562 (11) | 4.757 (9) | +0.195 | 0.338 |
| `P30` | 4.433 (12) | 4.654 (10) | +0.221 | 0.301 |
| `T50` | 4.785 (10) | 4.628 (11) | −0.157 | 0.374 |
| `htBleed` | 5.084 (9) | 4.553 (12) | −0.531 | 0.0077 |
| `W32` | 3.873 (13) | 3.659 (13) | −0.214 | 0.065 |
| `phi` | 3.733 (14) | 3.168 (14) | −0.565 | 0.061 |
| All fourteen, added | 76.938 | 75.534 | | |

### Walk starts, default, wiring check

| Sensor | Usual set, score (rank) | NRc also joined to T24, score (rank) | Check minus usual | p |
|---|---|---|---|---|
| `T24` | 0.312 (1) | 0.317 (1) | +0.005 | 0.325 |
| `Nf` | 0.307 (2) | 0.295 (2) | −0.012 | 0.02 |
| `NRf` | 0.304 (3) | 0.290 (3) | −0.014 | 0.022 |
| `BPR` | 0.264 (4) | 0.255 (4) | −0.009 | 0.043 |
| `T30` | 0.183 (5) | 0.175 (5) | −0.008 | 0.231 |
| `NRc` | 0.162 (8) | 0.173 (6) | +0.012 | 0.011 |
| `W31` | 0.175 (6) | 0.157 (7) | −0.017 | 0.07 |
| `Ps30` | 0.147 (9) | 0.144 (8) | −0.004 | 0.641 |
| `Nc` | 0.163 (7) | 0.142 (9) | −0.021 | 0.00081 |
| `P30` | 0.142 (11) | 0.138 (10) | −0.003 | 0.681 |
| `htBleed` | 0.143 (10) | 0.136 (11) | −0.008 | 0.246 |
| `T50` | 0.130 (12) | 0.121 (12) | −0.009 | 0.0052 |
| `phi` | 0.110 (13) | 0.112 (13) | +0.002 | 0.841 |
| `W32` | 0.105 (14) | 0.090 (14) | −0.015 | 0.015 |
| All fourteen, added | 2.647 | 2.545 | | |

### Second expectation, default

| Sensor | Paper's set | Usual set | NRc also joined to T24 | Check minus usual set | p | Part of the way back to the paper's set |
|---|---|---|---|---|---|---|
| `Nc` | 8.099 | 6.166 | 5.568 | −0.598 | 0.0060 | −0.31 |
| `W31` | 7.092 | 6.062 | 5.505 | −0.556 | 0.0046 | −0.54 |
| `Nf` | 4.799 | 6.611 | 6.437 | −0.174 | 0.191 | 0.10 |
| `NRf` | 4.683 | 6.451 | 6.271 | −0.180 | 0.197 | 0.10 |
| `BPR` | 4.061 | 5.577 | 5.416 | −0.160 | 0.2 | 0.11 |
| `NRc` | — | 6.185 | 7.178 | +0.993 | 0.0027 | — |

### Shapley values, lstm, wiring check

| Sensor | Usual set, cycles (rank) | NRc also joined to T24, cycles (rank) | Check minus usual | p |
|---|---|---|---|---|
| `Ps30` | 8.439 (1) | 8.999 (1) | +0.561 | 0.675 |
| `NRf` | 8.175 (2) | 7.302 (2) | −0.873 | 0.584 |
| `Nf` | 6.734 (4) | 6.673 (3) | −0.061 | 0.964 |
| `phi` | 5.998 (6) | 6.528 (4) | +0.530 | 0.629 |
| `T50` | 4.424 (8) | 6.113 (5) | +1.689 | 0.138 |
| `P30` | 6.185 (5) | 6.044 (6) | −0.141 | 0.949 |
| `NRc` | 6.759 (3) | 5.684 (7) | −1.075 | 0.52 |
| `T24` | 5.702 (7) | 5.063 (8) | −0.639 | 0.017 |
| `W31` | 3.957 (10) | 4.343 (9) | +0.386 | 0.578 |
| `BPR` | 3.564 (11) | 3.900 (10) | +0.337 | 0.443 |
| `Nc` | 4.240 (9) | 3.556 (11) | −0.684 | 0.41 |
| `W32` | 2.513 (13) | 3.121 (12) | +0.609 | 0.35 |
| `htBleed` | 2.817 (12) | 3.003 (13) | +0.186 | 0.474 |
| `T30` | 1.782 (14) | 1.620 (14) | −0.162 | 0.684 |
| All fourteen, added | 71.289 | 71.951 | | |

### Walk starts, lstm, wiring check

| Sensor | Usual set, score (rank) | NRc also joined to T24, score (rank) | Check minus usual | p |
|---|---|---|---|---|
| `Ps30` | 0.400 (1) | 0.426 (1) | +0.027 | 0.696 |
| `NRf` | 0.326 (2) | 0.316 (2) | −0.009 | 0.881 |
| `phi` | 0.303 (3) | 0.269 (3) | −0.034 | 0.471 |
| `P30` | 0.289 (4) | 0.266 (4) | −0.023 | 0.727 |
| `T50` | 0.219 (10) | 0.256 (5) | +0.037 | 0.428 |
| `NRc` | 0.262 (7) | 0.241 (6) | −0.022 | 0.508 |
| `W31` | 0.223 (9) | 0.239 (7) | +0.015 | 0.425 |
| `BPR` | 0.185 (11) | 0.237 (8) | +0.052 | 0.013 |
| `Nc` | 0.264 (6) | 0.227 (9) | −0.036 | 0.4 |
| `T24` | 0.273 (5) | 0.221 (10) | −0.052 | 0.185 |
| `Nf` | 0.249 (8) | 0.212 (11) | −0.037 | 0.327 |
| `htBleed` | 0.175 (12) | 0.176 (12) | +0.002 | 0.905 |
| `W32` | 0.120 (13) | 0.123 (13) | +0.004 | 0.906 |
| `T30` | 0.112 (14) | 0.116 (14) | +0.004 | 0.89 |
| All fourteen, added | 3.398 | 3.326 | | |

### Second expectation, lstm

| Sensor | Paper's set | Usual set | NRc also joined to T24 | Check minus usual set | p | Part of the way back to the paper's set |
|---|---|---|---|---|---|---|
| `Nc` | 9.387 | 4.240 | 3.556 | −0.684 | 0.41 | −0.13 |
| `W31` | 4.931 | 3.957 | 4.343 | +0.386 | 0.578 | 0.40 |
| `Nf` | 5.577 | 6.734 | 6.673 | −0.061 | 0.964 | 0.05 |
| `NRf` | 7.919 | 8.175 | 7.302 | −0.873 | 0.584 | 3.40 |
| `BPR` | 4.222 | 3.564 | 3.900 | +0.337 | 0.443 | 0.51 |
| `NRc` | — | 6.759 | 5.684 | −1.075 | 0.52 | — |

