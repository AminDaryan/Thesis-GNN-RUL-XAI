### Seeds 42 to 46

- mean squared error, averaged over seeds: paper's set 187.77, usual set 165.23, difference -22.54
- engines lower with the usual set: 48 of 100
- the five that gain most carry -40.26, 1.79 of the net difference; the other 95 carry +17.72

| Engine | Remaining life | Mean prediction, paper's set | Mean prediction, usual set | Term, usual minus paper |
|---|---|---|---|---|
| 25 | 125 | 77.1 | 109.0 | -21.851 |
| 79 | 63 | 102.0 | 94.0 | -5.599 |
| 27 | 66 | 100.8 | 92.9 | -5.571 |
| 19 | 87 | 116.2 | 106.8 | -4.601 |
| 73 | 125 | 104.5 | 111.6 | -2.636 |
| 74 | 125 | 111.9 | 106.4 | +1.742 |
| 15 | 83 | 93.2 | 101.2 | +2.088 |
| 67 | 77 | 114.9 | 119.0 | +3.307 |
| 1 | 112 | 104.6 | 90.0 | +4.517 |
| 96 | 125 | 109.3 | 94.3 | +6.192 |

### Seeds 47 to 66

- mean squared error, averaged over seeds: paper's set 178.04, usual set 162.58, difference -15.46
- engines lower with the usual set: 46 of 100
- the five that gain most carry -32.01, 2.07 of the net difference; the other 95 carry +16.55

| Engine | Remaining life | Mean prediction, paper's set | Mean prediction, usual set | Term, usual minus paper |
|---|---|---|---|---|
| 25 | 125 | 86.8 | 109.2 | -12.782 |
| 27 | 66 | 101.5 | 92.3 | -5.501 |
| 79 | 63 | 98.7 | 90.1 | -5.326 |
| 19 | 87 | 116.7 | 106.6 | -4.948 |
| 55 | 125 | 100.3 | 108.4 | -3.449 |
| 15 | 83 | 96.0 | 102.4 | +2.083 |
| 7 | 91 | 108.4 | 114.5 | +2.416 |
| 67 | 77 | 114.0 | 119.0 | +3.875 |
| 96 | 125 | 105.1 | 96.2 | +4.170 |
| 1 | 112 | 107.4 | 91.6 | +4.268 |

Per-engine differences, seeds 42 to 46 against the replication's: Spearman 0.758 (p 6.4e-20); five that gain most in both: [19, 25, 27, 79]

### Engine 25 in every configuration, seeds 42 to 46: mean prediction, the lowest and highest seed in brackets

| Configuration | Paper's set | Usual set |
|---|---|---|
| complete | 104.3 (102.6 to 106.3) | 108.1 (106.9 to 109.6) |
| correlation | 116.4 (115.3 to 117.9) | 117.0 (115.4 to 118.3) |
| default | 106.1 (105.0 to 107.3) | 108.2 (105.3 to 113.2) |
| last_cycle_paper_procedure | 107.3 (105.3 to 108.7) | 107.1 (106.4 to 108.6) |
| lstm | 116.4 (109.5 to 122.5) | 118.1 (113.0 to 123.2) |
| lstm_complete | 120.2 (115.0 to 122.5) | 117.5 (107.3 to 122.9) |
| lstm_correlation | 115.2 (107.4 to 121.1) | 118.2 (113.7 to 122.0) |
| lstm_nogcn | 116.2 (112.3 to 118.7) | 116.0 (110.5 to 121.1) |
| lstm_paper_procedure | 116.4 (101.7 to 124.8) | 123.3 (119.2 to 124.9) |
| lstm_random | 117.8 (108.7 to 122.7) | 114.6 (101.7 to 119.9) |
| lstm_rewired | 117.3 (110.2 to 121.7) | 119.3 (113.8 to 122.4) |
| nogcn | 118.7 (117.9 to 119.9) | 118.2 (116.7 to 119.2) |
| random | 113.6 (109.8 to 119.0) | 111.5 (107.6 to 114.9) |
| rewired | 113.1 (110.2 to 116.5) | 112.6 (110.5 to 114.8) |
| tcn16 | 117.9 (114.7 to 121.6) | 118.9 (117.7 to 122.1) |
| window_summary | 77.1 (64.6 to 99.2) | 109.0 (107.5 to 113.4) |
