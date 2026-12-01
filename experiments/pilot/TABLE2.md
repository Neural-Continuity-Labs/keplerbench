# Table 2 of the paper, regenerated

Median absolute residual on Tycho's Mars declinations in arcmin, with epoch-bootstrap 95 percent intervals.
The six fitted and reference rows come from `results.json` (10,000 resamples, seed 20260829); the AI Feynman row
comes from `../aifeynman/runs/phases_20s/scored_phases.json` (2,000 resamples, seed 23).

| Model | Type | Eff. dof | In sample (arcmin) | Held out (arcmin) |
|---|---|---:|---:|---:|
| Oracle (true orbit, no fitting) | reference | 0 | 2.16 [1.79, 2.49] | 2.81 [2.42, 3.33] |
| Ellipse fitted to Tycho (Keplerian) | physical law | 6 | 1.59 [1.41, 1.88] | 1.33 [1.07, 1.72] |
| Ptolemaic epicycles (25 terms) | flexible fit | 25 | 6.90 [5.48, 8.32] | 1313.24 [1225.92, 1543.66] |
| Flexible curve fit (Gaussian process) | flexible fit | 121 | 0.67 [0.50, 0.88] | 1173.90 [1154.38, 1182.83] |
| Sine-wave fit (ridge) | control | 145 | 4.30 [3.47, 5.13] | 1296.09 [1203.84, 1310.64] |
| Symbolic regression (AI Feynman) | control | -- | 623.25 [537.92, 650.80] | 1101.98 [1098.08, 1114.80] |
| Constant (training mean) | control | 1 | 714.09 [621.93, 761.32] | 966.14 [960.26, 983.93] |

## Held-out campaigns

| Campaign | n | Keplerian | Oracle (modern elements) |
|---|---:|---:|---:|
| 1594 | 5 | 0.32, 6.71, 7.09, 8.37, 11.35 | 2.22, 6.91, 7.58, 8.39, 10.14 |
| 1595 | 56 | 1.26 [1.02, 1.45] | 2.87 [2.52, 3.43] |
| 1596 | 20 | 1.02 [0.59, 2.61] | 1.16 [0.71, 1.72] |
| 1600 | 7 | 25.11, 37.48, 43.66, 43.84, 61.30, 64.29, 66.41 | 21.87, 34.52, 40.90, 41.11, 67.23, 70.36, 72.61 |

## Held-out horizon (Keplerian against the Gaussian process)

| Horizon (days after training) | Keplerian | Gaussian process |
|---|---:|---:|
| 0-780d (n = 71) | 1.10 [0.83, 1.36] | 1157.56 [1016.03, 1173.77] |
| 780-1560d (n = 10) | 2.71 [1.91, 4.54] | 1500.49 [1440.74, 1553.60] |
| 1560-2340d (n = 7) | 25.11, 37.48, 43.66, 43.84, 61.30, 64.29, 66.41 | 1396.33, 1410.99, 1425.75, 1527.10, 1531.29, 1548.71, 1557.65 |

## Facts quoted in the paper

- epochs 356 (train 268, held out 88); held-out campaigns {'1594': 5, '1595': 56, '1596': 20, '1600': 7}
- gross errors above 60 arcmin: 18 (15 in training, 9 sign flips)
- transit altitude 6.1 to 61.4 deg; Spearman rho of residual against altitude -0.166 (p = 2.2e-03)
- signed median residual shift between windows 2.16 arcmin; altitude-corrected Keplerian refit held out 1.57 arcmin
- Keplerian degeneracy: ['M0', 'a'] correlate at 0.982
- Keplerian restarts at the global optimum 8/61; blind restarts (no modern start) reach held out 1.33 arcmin
- Gaussian process effective dof 121.1, 8 starts, negative log likelihood -1263.17
- epicycle K selected inside training: forward chaining 3, blocked folds 15; the table reports the saturated K = 25
- runtime 492.7 s on one CPU; python 3.14.6, numpy 2.4.2, scipy 1.17.1
