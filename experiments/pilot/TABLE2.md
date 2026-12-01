# Table 2 of the paper, regenerated

Median absolute residual on Tycho's Mars declinations in arcmin, with epoch-bootstrap 95 percent intervals.
The six fitted and reference rows come from `results.json` (10,000 resamples, seed 20260829); the AI Feynman row
comes from `../aifeynman/runs/phases_20s/scored_phases.json` (2,000 resamples, seed 23).

| Model | Type | Eff. dof | In sample (arcmin) | Held out (arcmin) |
|---|---|---:|---:|---:|
| Oracle (true orbit, no fitting) | reference | 0 | 2.32 [1.85, 2.60] | 2.59 [2.23, 3.06] |
| Ellipse fitted to Tycho (Keplerian) | physical law | 6 | 1.65 [1.41, 1.90] | 1.24 [0.96, 1.63] |
| Ptolemaic epicycles (25 terms) | flexible fit | 25 | 3.52 [2.88, 4.39] | 592.96 [383.31, 717.75] |
| Flexible curve fit (Gaussian process) | flexible fit | 79 | 1.22 [0.93, 1.63] | 829.46 [808.63, 834.67] |
| Sine-wave fit (ridge) | control | 145 | 5.16 [4.25, 6.10] | 1743.07 [1336.63, 2694.13] |
| Symbolic regression (AI Feynman) | control | -- | 616.99 [531.18, 637.02] | 1106.15 [1102.06, 1124.32] |
| Constant (training mean) | control | 1 | 717.86 [674.51, 777.41] | 971.47 [965.68, 995.84] |

## Held-out campaigns

| Campaign | n | Keplerian | Oracle (modern elements) |
|---|---:|---:|---:|
| 1594 | 4 | 0.21, 6.69, 7.07, 8.35 | 2.23, 6.91, 7.58, 8.39 |
| 1595 | 55 | 1.12 [0.81, 1.47] | 2.85 [2.52, 3.35] |
| 1596 | 20 | 1.14 [0.73, 2.66] | 1.16 [0.71, 1.73] |
| 1600 | 7 | 4.64, 4.68, 5.03, 5.86, 6.95, 7.18, 8.87 | 1.46, 1.72, 1.75, 2.88, 3.51, 3.94, 5.58 |

## Held-out horizon (Keplerian against the Gaussian process)

| Horizon (days after training) | Keplerian | Gaussian process |
|---|---:|---:|
| 0-780d (n = 69) | 0.96 [0.76, 1.32] | 811.66 [782.59, 829.11] |
| 780-1560d (n = 10) | 2.76 [1.96, 4.52] | 1169.77 [1045.77, 1210.55] |
| 1560-2340d (n = 7) | 4.64, 4.68, 5.03, 5.86, 6.95, 7.18, 8.87 | 1255.10, 1270.39, 1285.75, 1399.41, 1403.40, 1419.63, 1427.22 |

## Facts quoted in the paper

- epochs 340 (train 254, held out 86); held-out campaigns {'1594': 4, '1595': 55, '1596': 20, '1600': 7}
- gross errors above 60 arcmin: 16 (16 in training, 9 sign flips)
- transit altitude 6.1 to 61.4 deg; Spearman rho of residual against altitude -0.189 (p = 6.4e-04)
- signed median residual shift between windows 2.36 arcmin; altitude-corrected Keplerian refit held out 1.36 arcmin
- Keplerian degeneracy: ['a', 'M0'] correlate at 0.982
- Keplerian restarts at the global optimum 8/61; blind restarts (no modern start) reach held out 1.24 arcmin
- Gaussian process effective dof 79.0, 8 starts, negative log likelihood -1181.54
- epicycle K selected inside training: forward chaining 3, blocked folds 25; the table reports the saturated K = 25
- runtime 403.2 s on one CPU; python 3.14.6, numpy 2.4.2, scipy 1.17.1
