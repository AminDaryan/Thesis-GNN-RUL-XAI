# The paper's fourteen sensors against the usual fourteen, FD001

Runs: 34. Each configuration five seeds, 42 to 46, paired by seed.

## The set, test RMSE: common minus paper (bar 0.05 / 16 = 0.00313)

| Configuration | Paper's set | Usual set | Usual minus paper | 95 % t-interval | Seeds lower | p | d_z | Resampled engines, 95 % |
|---|---|---|---|---|---|---|---|---|
| Default: last reading, Table 3 graph | 16.604 ± 0.289 | 16.412 ± 0.603 | -0.192 | [-0.857, +0.473] | 4/5 | 0.4675 | -0.36 | [-0.94, +0.49] |
| Every pair of sensors joined | 19.281 ± 0.432 | 19.337 ± 0.251 | +0.056 | [-0.443, +0.555] | 3/5 | 0.7707 | +0.14 | [-1.74, +1.75] |
| Correlation graph | 16.593 ± 0.368 | 17.507 ± 0.495 | +0.913 | [+0.638, +1.189] | 0/5 | 0.0008 | +4.12 | [+0.10, +1.76] |
| Random graph | 16.662 ± 0.851 | 16.786 ± 0.711 | +0.123 | [-1.156, +1.402] | 1/5 | 0.8024 | +0.12 | [-0.42, +0.66] |
| Rewired graph | 16.755 ± 0.623 | 16.965 ± 0.911 | +0.209 | [-0.610, +1.029] | 2/5 | 0.5172 | +0.32 | [-0.59, +0.92] |
| No graph layers | 16.720 ± 0.487 | 16.774 ± 0.345 | +0.055 | [-0.398, +0.507] | 4/5 | 0.7546 | +0.15 | [-0.25, +0.34] |
| Window summary stage | 13.694 ± 0.549 | 12.851 ± 0.312 | -0.843 | [-1.635, -0.051] | 5/5 | 0.0418 | -1.32 | [-2.76, +0.80] |
| TCN stage, width 16 | 12.692 ± 0.414 | 12.744 ± 0.363 | +0.052 | [-0.331, +0.434] | 3/5 | 0.7271 | +0.17 | [-0.76, +0.85] |
| LSTM stage, best pass restored | 13.391 ± 0.715 | 13.455 ± 0.670 | +0.064 | [-1.049, +1.178] | 2/5 | 0.8805 | +0.07 | [-0.76, +0.87] |
| LSTM, every pair joined | 13.353 ± 0.637 | 13.700 ± 0.570 | +0.347 | [-0.090, +0.783] | 0/5 | 0.0921 | +0.99 | [-0.33, +1.00] |
| LSTM, correlation graph | 13.552 ± 1.165 | 13.899 ± 0.763 | +0.346 | [-0.767, +1.460] | 2/5 | 0.4365 | +0.39 | [-0.56, +1.19] |
| LSTM, random graph | 13.808 ± 0.624 | 13.533 ± 0.972 | -0.275 | [-1.130, +0.581] | 4/5 | 0.4232 | -0.40 | [-0.87, +0.32] |
| LSTM, rewired graph | 13.721 ± 0.240 | 13.959 ± 0.821 | +0.238 | [-0.864, +1.341] | 1/5 | 0.5809 | +0.27 | [-0.56, +1.00] |
| LSTM, no graph layers | 13.131 ± 0.500 | 13.269 ± 0.317 | +0.138 | [-0.630, +0.905] | 3/5 | 0.6441 | +0.22 | [-0.42, +0.70] |
| Last reading, paper's procedure | 16.799 ± 0.118 | 16.856 ± 0.224 | +0.056 | [-0.235, +0.348] | 2/5 | 0.6195 | +0.24 | [-1.24, +1.35] |
| LSTM, paper's procedure | 16.473 ± 0.809 | 15.179 ± 1.414 | -1.294 | [-2.653, +0.066] | 4/5 | 0.0575 | -1.18 | [-3.03, +0.38] |

## The set, other measures: common minus paper

| Configuration | Measure | Paper's set | Usual set | Usual minus paper | p |
|---|---|---|---|---|---|
| Default: last reading, Table 3 graph | score | 575.080 ± 42.067 | 619.856 ± 130.901 | +44.775 | 0.5671 |
| Default: last reading, Table 3 graph | r2 | 0.828 ± 0.006 | 0.832 ± 0.013 | +0.004 | 0.4872 |
| Default: last reading, Table 3 graph | asue | 11.484 ± 0.925 | 11.658 ± 0.542 | +0.174 | 0.4688 |
| Default: last reading, Table 3 graph | validation_rmse | 21.177 ± 0.828 | 20.040 ± 1.096 | -1.138 | 0.0098 |
| Every pair of sensors joined | score | 796.202 ± 78.790 | 1355.089 ± 139.966 | +558.887 | 0.0002 |
| Every pair of sensors joined | r2 | 0.768 ± 0.010 | 0.767 ± 0.006 | -0.001 | 0.7798 |
| Every pair of sensors joined | asue | 13.807 ± 0.402 | 12.401 ± 0.271 | -1.406 | 0.0005 |
| Every pair of sensors joined | validation_rmse | 22.617 ± 0.617 | 21.506 ± 1.181 | -1.111 | 0.0590 |
| Correlation graph | score | 1017.813 ± 307.391 | 1593.644 ± 446.535 | +575.830 | 0.0017 |
| Correlation graph | r2 | 0.828 ± 0.008 | 0.809 ± 0.011 | -0.019 | 0.0010 |
| Correlation graph | asue | 9.876 ± 0.348 | 10.547 ± 0.693 | +0.671 | 0.1793 |
| Correlation graph | validation_rmse | 19.163 ± 1.539 | 19.335 ± 1.449 | +0.172 | 0.0670 |
| Random graph | score | 662.953 ± 147.223 | 641.205 ± 54.736 | -21.748 | 0.7078 |
| Random graph | r2 | 0.827 ± 0.017 | 0.824 ± 0.015 | -0.002 | 0.8109 |
| Random graph | asue | 11.474 ± 0.507 | 11.573 ± 1.366 | +0.099 | 0.8671 |
| Random graph | validation_rmse | 19.349 ± 1.386 | 19.402 ± 1.103 | +0.053 | 0.7993 |
| Rewired graph | score | 686.880 ± 112.727 | 760.774 ± 215.078 | +73.894 | 0.2407 |
| Rewired graph | r2 | 0.825 ± 0.013 | 0.820 ± 0.019 | -0.005 | 0.4911 |
| Rewired graph | asue | 11.475 ± 0.753 | 10.524 ± 0.596 | -0.952 | 0.0108 |
| Rewired graph | validation_rmse | 19.297 ± 1.388 | 19.396 ± 1.464 | +0.099 | 0.7586 |
| No graph layers | score | 791.481 ± 88.808 | 813.895 ± 78.931 | +22.414 | 0.5004 |
| No graph layers | r2 | 0.826 ± 0.010 | 0.825 ± 0.007 | -0.001 | 0.7642 |
| No graph layers | asue | 9.813 ± 0.877 | 9.865 ± 0.765 | +0.053 | 0.8434 |
| No graph layers | validation_rmse | 18.723 ± 1.619 | 18.643 ± 1.630 | -0.080 | 0.0123 |
| Window summary stage | score | 378.365 ± 54.701 | 287.185 ± 47.200 | -91.180 | 0.0233 |
| Window summary stage | r2 | 0.883 ± 0.010 | 0.897 ± 0.005 | +0.014 | 0.0446 |
| Window summary stage | asue | 8.884 ± 0.530 | 8.778 ± 0.381 | -0.106 | 0.7718 |
| Window summary stage | validation_rmse | 15.796 ± 0.461 | 14.588 ± 0.515 | -1.208 | 0.0044 |
| TCN stage, width 16 | score | 296.834 ± 31.824 | 275.544 ± 21.104 | -21.290 | 0.2706 |
| TCN stage, width 16 | r2 | 0.900 ± 0.007 | 0.899 ± 0.006 | -0.001 | 0.7303 |
| TCN stage, width 16 | asue | 7.913 ± 1.218 | 8.591 ± 1.563 | +0.678 | 0.1320 |
| TCN stage, width 16 | validation_rmse | 13.615 ± 0.756 | 13.443 ± 0.632 | -0.172 | 0.3960 |
| LSTM stage, best pass restored | score | 341.253 ± 76.181 | 326.802 ± 43.854 | -14.451 | 0.7203 |
| LSTM stage, best pass restored | r2 | 0.888 ± 0.012 | 0.887 ± 0.011 | -0.001 | 0.8827 |
| LSTM stage, best pass restored | asue | 8.623 ± 1.921 | 8.631 ± 0.648 | +0.008 | 0.9929 |
| LSTM stage, best pass restored | validation_rmse | 14.085 ± 0.660 | 13.903 ± 0.675 | -0.182 | 0.5121 |
| LSTM, every pair joined | score | 303.881 ± 36.240 | 336.181 ± 34.076 | +32.300 | 0.1831 |
| LSTM, every pair joined | r2 | 0.889 ± 0.011 | 0.883 ± 0.010 | -0.006 | 0.0938 |
| LSTM, every pair joined | asue | 8.755 ± 1.082 | 8.715 ± 0.810 | -0.040 | 0.9373 |
| LSTM, every pair joined | validation_rmse | 13.992 ± 0.284 | 13.811 ± 0.403 | -0.181 | 0.3561 |
| LSTM, correlation graph | score | 315.080 ± 67.547 | 356.495 ± 83.280 | +41.416 | 0.1706 |
| LSTM, correlation graph | r2 | 0.885 ± 0.019 | 0.879 ± 0.013 | -0.006 | 0.4634 |
| LSTM, correlation graph | asue | 9.766 ± 1.245 | 9.269 ± 1.407 | -0.497 | 0.6670 |
| LSTM, correlation graph | validation_rmse | 13.652 ± 0.760 | 13.731 ± 0.875 | +0.079 | 0.8907 |
| LSTM, random graph | score | 345.325 ± 60.611 | 303.387 ± 47.416 | -41.938 | 0.1784 |
| LSTM, random graph | r2 | 0.881 ± 0.011 | 0.885 ± 0.016 | +0.004 | 0.4613 |
| LSTM, random graph | asue | 9.971 ± 0.985 | 9.791 ± 0.981 | -0.180 | 0.7796 |
| LSTM, random graph | validation_rmse | 14.009 ± 0.799 | 13.869 ± 0.483 | -0.140 | 0.5807 |
| LSTM, rewired graph | score | 344.702 ± 50.349 | 343.525 ± 51.670 | -1.177 | 0.9778 |
| LSTM, rewired graph | r2 | 0.883 ± 0.004 | 0.878 ± 0.014 | -0.004 | 0.5475 |
| LSTM, rewired graph | asue | 9.242 ± 0.889 | 9.731 ± 1.668 | +0.489 | 0.5740 |
| LSTM, rewired graph | validation_rmse | 14.075 ± 0.492 | 14.241 ± 0.838 | +0.165 | 0.5225 |
| LSTM, no graph layers | score | 284.119 ± 39.582 | 311.203 ± 71.429 | +27.084 | 0.2289 |
| LSTM, no graph layers | r2 | 0.892 ± 0.008 | 0.890 ± 0.005 | -0.002 | 0.6523 |
| LSTM, no graph layers | asue | 9.327 ± 0.601 | 9.386 ± 1.317 | +0.059 | 0.8863 |
| LSTM, no graph layers | validation_rmse | 13.770 ± 0.567 | 13.722 ± 0.676 | -0.048 | 0.5620 |
| Last reading, paper's procedure | score | 616.506 ± 23.436 | 824.398 ± 52.323 | +207.891 | 0.0006 |
| Last reading, paper's procedure | r2 | 0.824 ± 0.002 | 0.823 ± 0.005 | -0.001 | 0.6130 |
| Last reading, paper's procedure | asue | 11.813 ± 0.268 | 12.752 ± 0.447 | +0.939 | 0.0171 |
| LSTM, paper's procedure | score | 664.746 ± 403.266 | 566.936 ± 266.130 | -97.810 | 0.5261 |
| LSTM, paper's procedure | r2 | 0.831 ± 0.017 | 0.856 ± 0.026 | +0.025 | 0.0533 |
| LSTM, paper's procedure | asue | 10.152 ± 1.462 | 9.627 ± 0.757 | -0.525 | 0.5639 |

## Ablations, test RMSE: variant minus reference (interaction bar 0.05 / 14 = 0.00357)

| Variant | Reference | Set | Effect | 95 % t-interval | Seeds lower | p | d_z | Resampled, 95 % |
|---|---|---|---|---|---|---|---|---|
| Every pair of sensors joined | Default: last reading, Table 3 graph | paper | +2.677 | [+2.297, +3.056] | 0/5 | 0.0000 | +8.76 | [+0.71, +4.70] |
| Every pair of sensors joined | Default: last reading, Table 3 graph | common | +2.925 | [+2.391, +3.459] | 0/5 | 0.0001 | +6.80 | [+0.77, +5.18] |
| Every pair of sensors joined | Default: last reading, Table 3 graph | common minus paper | +0.248 | [-0.530, +1.026] | 1/5 | 0.4261 | +0.40 | [-1.33, +1.76] |
| Correlation graph | Default: last reading, Table 3 graph | paper | -0.011 | [-0.601, +0.580] | 2/5 | 0.9628 | -0.02 | [-2.21, +2.34] |
| Correlation graph | Default: last reading, Table 3 graph | common | +1.095 | [+0.479, +1.711] | 0/5 | 0.0079 | +2.21 | [-1.20, +3.78] |
| Correlation graph | Default: last reading, Table 3 graph | common minus paper | +1.106 | [+0.604, +1.607] | 0/5 | 0.0036 | +2.74 | [+0.24, +2.03] |
| Random graph | Default: last reading, Table 3 graph | paper | +0.058 | [-1.093, +1.210] | 2/5 | 0.8946 | +0.06 | [-1.41, +1.46] |
| Random graph | Default: last reading, Table 3 graph | common | +0.374 | [-1.174, +1.922] | 2/5 | 0.5394 | +0.30 | [-0.82, +1.58] |
| Random graph | Default: last reading, Table 3 graph | common minus paper | +0.315 | [-1.513, +2.144] | 1/5 | 0.6572 | +0.21 | [-0.42, +1.08] |
| Rewired graph | Default: last reading, Table 3 graph | paper | +0.151 | [-0.598, +0.900] | 2/5 | 0.6050 | +0.25 | [-1.57, +1.85] |
| Rewired graph | Default: last reading, Table 3 graph | common | +0.553 | [-0.304, +1.410] | 1/5 | 0.1477 | +0.80 | [-0.62, +1.65] |
| Rewired graph | Default: last reading, Table 3 graph | common minus paper | +0.402 | [-0.645, +1.448] | 2/5 | 0.3468 | +0.48 | [-0.64, +1.41] |
| No graph layers | Default: last reading, Table 3 graph | paper | +0.116 | [-0.396, +0.628] | 2/5 | 0.5647 | +0.28 | [-1.72, +1.81] |
| No graph layers | Default: last reading, Table 3 graph | common | +0.362 | [-0.403, +1.127] | 2/5 | 0.2589 | +0.59 | [-1.28, +1.89] |
| No graph layers | Default: last reading, Table 3 graph | common minus paper | +0.247 | [-0.640, +1.133] | 2/5 | 0.4829 | +0.35 | [-0.39, +0.94] |
| Window summary stage | Default: last reading, Table 3 graph | paper | -2.910 | [-3.677, -2.143] | 5/5 | 0.0005 | -4.71 | [-5.31, -0.36] |
| Window summary stage | Default: last reading, Table 3 graph | common | -3.561 | [-3.977, -3.145] | 5/5 | 0.0000 | -10.63 | [-5.83, -1.28] |
| Window summary stage | Default: last reading, Table 3 graph | common minus paper | -0.651 | [-1.563, +0.261] | 4/5 | 0.1187 | -0.89 | [-2.64, +1.13] |
| TCN stage, width 16 | Default: last reading, Table 3 graph | paper | -3.912 | [-4.364, -3.459] | 5/5 | 0.0000 | -10.74 | [-6.23, -1.57] |
| TCN stage, width 16 | Default: last reading, Table 3 graph | common | -3.668 | [-4.756, -2.580] | 5/5 | 0.0007 | -4.19 | [-6.45, -0.96] |
| TCN stage, width 16 | Default: last reading, Table 3 graph | common minus paper | +0.244 | [-0.469, +0.956] | 1/5 | 0.3962 | +0.42 | [-0.84, +1.38] |
| LSTM stage, best pass restored | Default: last reading, Table 3 graph | paper | -3.213 | [-4.261, -2.166] | 5/5 | 0.0010 | -3.81 | [-5.39, -1.05] |
| LSTM stage, best pass restored | Default: last reading, Table 3 graph | common | -2.957 | [-4.376, -1.538] | 5/5 | 0.0044 | -2.59 | [-5.52, -0.43] |
| LSTM stage, best pass restored | Default: last reading, Table 3 graph | common minus paper | +0.256 | [-1.193, +1.706] | 1/5 | 0.6492 | +0.22 | [-0.88, +1.42] |
| LSTM, every pair joined | LSTM stage, best pass restored | paper | -0.038 | [-0.676, +0.601] | 2/5 | 0.8782 | -0.07 | [-0.69, +0.65] |
| LSTM, every pair joined | LSTM stage, best pass restored | common | +0.245 | [-0.266, +0.756] | 2/5 | 0.2542 | +0.59 | [-0.39, +0.94] |
| LSTM, every pair joined | LSTM stage, best pass restored | common minus paper | +0.283 | [-0.438, +1.003] | 1/5 | 0.3374 | +0.49 | [-0.62, +1.24] |
| LSTM, correlation graph | LSTM stage, best pass restored | paper | +0.162 | [-0.961, +1.284] | 1/5 | 0.7098 | +0.18 | [-0.80, +1.18] |
| LSTM, correlation graph | LSTM stage, best pass restored | common | +0.444 | [-0.537, +1.425] | 1/5 | 0.2774 | +0.56 | [-0.43, +1.38] |
| LSTM, correlation graph | LSTM stage, best pass restored | common minus paper | +0.282 | [-0.957, +1.522] | 2/5 | 0.5616 | +0.28 | [-0.69, +1.25] |
| LSTM, random graph | LSTM stage, best pass restored | paper | +0.417 | [-0.870, +1.704] | 2/5 | 0.4191 | +0.40 | [-0.25, +1.09] |
| LSTM, random graph | LSTM stage, best pass restored | common | +0.078 | [-0.820, +0.976] | 3/5 | 0.8211 | +0.11 | [-0.54, +0.74] |
| LSTM, random graph | LSTM stage, best pass restored | common minus paper | -0.339 | [-1.142, +0.464] | 3/5 | 0.3061 | -0.52 | [-1.19, +0.52] |
| LSTM, rewired graph | LSTM stage, best pass restored | paper | +0.330 | [-0.700, +1.360] | 2/5 | 0.4238 | +0.40 | [-0.37, +1.07] |
| LSTM, rewired graph | LSTM stage, best pass restored | common | +0.504 | [-0.286, +1.294] | 0/5 | 0.1511 | +0.79 | [-0.13, +1.17] |
| LSTM, rewired graph | LSTM stage, best pass restored | common minus paper | +0.174 | [-1.062, +1.410] | 2/5 | 0.7159 | +0.17 | [-0.65, +1.07] |
| LSTM, no graph layers | LSTM stage, best pass restored | paper | -0.259 | [-0.868, +0.349] | 3/5 | 0.3023 | -0.53 | [-1.21, +0.78] |
| LSTM, no graph layers | LSTM stage, best pass restored | common | -0.186 | [-1.230, +0.858] | 3/5 | 0.6472 | -0.22 | [-1.13, +0.80] |
| LSTM, no graph layers | LSTM stage, best pass restored | common minus paper | +0.074 | [-0.486, +0.633] | 3/5 | 0.7332 | +0.16 | [-0.76, +0.91] |
| LSTM, paper's procedure | Last reading, paper's procedure | paper | -0.326 | [-1.305, +0.652] | 3/5 | 0.4068 | -0.41 | [-3.30, +2.64] |
| LSTM, paper's procedure | Last reading, paper's procedure | common | -1.677 | [-3.240, -0.113] | 5/5 | 0.0408 | -1.33 | [-5.07, +1.70] |
| LSTM, paper's procedure | Last reading, paper's procedure | common minus paper | -1.350 | [-2.458, -0.242] | 5/5 | 0.0277 | -1.51 | [-3.33, +0.61] |

## The wiring check

| Configuration | Measure | First | Second | Difference | p |
|---|---|---|---|---|---|
| default | rmse | 16.412 ± 0.603 | 16.609 ± 0.653 | +0.197 | 0.3024 |
| default (check minus paper) | rmse | 16.604 ± 0.289 | 16.609 ± 0.653 | +0.005 | 0.9886 |
| default | score | 619.856 ± 130.901 | 706.518 ± 184.808 | +86.662 | 0.3009 |
| default (check minus paper) | score | 575.080 ± 42.067 | 706.518 ± 184.808 | +131.438 | 0.2389 |
| default | r2 | 0.832 ± 0.013 | 0.828 ± 0.014 | -0.004 | 0.2991 |
| default (check minus paper) | r2 | 0.828 ± 0.006 | 0.828 ± 0.014 | -0.000 | 0.9692 |
| default | asue | 11.658 ± 0.542 | 11.522 ± 0.873 | -0.136 | 0.6861 |
| default (check minus paper) | asue | 11.484 ± 0.925 | 11.522 ± 0.873 | +0.038 | 0.9216 |
| default | validation_rmse | 20.040 ± 1.096 | 19.876 ± 1.127 | -0.164 | 0.0007 |
| default (check minus paper) | validation_rmse | 21.177 ± 0.828 | 19.876 ± 1.127 | -1.301 | 0.0066 |
| lstm | rmse | 13.455 ± 0.670 | 13.531 ± 0.704 | +0.076 | 0.8379 |
| lstm (check minus paper) | rmse | 13.391 ± 0.715 | 13.531 ± 0.704 | +0.140 | 0.6572 |
| lstm | score | 326.802 ± 43.854 | 335.539 ± 49.460 | +8.736 | 0.7692 |
| lstm (check minus paper) | score | 341.253 ± 76.181 | 335.539 ± 49.460 | -5.715 | 0.9112 |
| lstm | r2 | 0.887 ± 0.011 | 0.886 ± 0.012 | -0.001 | 0.8341 |
| lstm (check minus paper) | r2 | 0.888 ± 0.012 | 0.886 ± 0.012 | -0.002 | 0.6569 |
| lstm | asue | 8.631 ± 0.648 | 9.410 ± 1.293 | +0.779 | 0.2607 |
| lstm (check minus paper) | asue | 8.623 ± 1.921 | 9.410 ± 1.293 | +0.787 | 0.5367 |
| lstm | validation_rmse | 13.903 ± 0.675 | 14.016 ± 0.650 | +0.113 | 0.7678 |
| lstm (check minus paper) | validation_rmse | 14.085 ± 0.660 | 14.016 ± 0.650 | -0.069 | 0.8878 |
