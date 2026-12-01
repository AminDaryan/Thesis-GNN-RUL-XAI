code: D:\Main\University\Thesis\Code\Thesis GNN RUL XAI

| Seeds | Set | Replaced | Engine 25 (remaining life 125), before | After | Test RMSE, before | After | Test engines whose prediction moves | Change in mean squared error | Engine 25's part of it |
|---|---|---|---|---|---|---|---|---|---|
| 42 to 46 | paper's | `P15` held at 21.61 | 77.1 (64.6 to 99.2) | 98.9 (81.7 to 113.7) | 13.694 | 12.883 | 29 to 31 | −21.54 | −16.58 |
| 42 to 46 | usual | `NRc` at its average | 109.0 (107.5 to 113.4) | 108.2 (106.3 to 111.4) | 12.851 | 13.850 | 100 to 100 | +26.77 | +0.27 |
| 47 to 66 | paper's | `P15` held at 21.61 | 86.8 (63.9 to 105.7) | 106.2 (95.1 to 116.5) | 13.339 | 12.723 | 29 to 31 | −16.00 | −11.41 |
| 47 to 66 | usual | `NRc` at its average | 109.2 (103.6 to 113.6) | 107.6 (100.7 to 111.7) | 12.748 | 13.910 | 99 to 100 | +30.98 | +0.53 |

P15's three numbers, rescaled, seed 42: engine 25 against the training windows
  last reading engine 25 +0.228; training windows 1st to 99th percentile -5.464 to +0.228; share of training windows below it 0.2470; test engines below it 21 of 99
  average      engine 25 -0.152; training windows 1st to 99th percentile -1.764 to +0.228; share of training windows below it 0.1782; test engines below it 14 of 99
  change       engine 25 +1.836; training windows 1st to 99th percentile -2.604 to +3.232; share of training windows below it 0.9525; test engines below it 94 of 99
  its 30 rescaled readings: [ 0.23 -5.46 -2.62 -1.2  -0.48 -0.13  0.05  0.14  0.18  0.21  0.22  0.22  0.23  0.23  0.23  0.23  0.23  0.23  0.23  0.23  0.23  0.23  0.23  0.23  0.23  0.23  0.23  0.23  0.23  0.23]
  its 30 raw readings (sensor_6), cycles 19 to 48: [21.61, 21.6, 21.61, 21.61, 21.61, 21.61, 21.61, 21.61, 21.61, 21.61, 21.61, 21.61, 21.61, 21.61, 21.61, 21.61, 21.61, 21.61, 21.61, 21.61, 21.61, 21.61, 21.61, 21.61, 21.61, 21.61, 21.61, 21.61, 21.61, 21.61]
  P15's values over the training rows: {21.61: 20225, 21.6: 406} of 20631
  test engines with a reading of 21.60 among their last 30: 22 of 100
