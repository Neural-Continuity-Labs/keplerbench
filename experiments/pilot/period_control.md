# Period control: ellipse with fixed period and circle with equant

Median absolute residual in arcmin on Tycho's Mars declinations, 254 training and 86 held-out epochs, with epoch-bootstrap 95 percent intervals (10,000 resamples, seed 20260829). Every model is fitted under the Huber loss at 5 arcmin from one prior-knowledge start and 60 random starts (seed 7). Written by `run_period_control.py`.

| Model | Parameters | Period | In sample (arcmin) | Held out (arcmin) | Starts at optimum |
|---|---:|---|---:|---:|---:|
| Ellipse, period from a (Table 2 row) | 6 | third law from the fitted a | 1.65 [1.41, 1.90] | 1.24 [0.96, 1.63] | 8/61 |
| Ellipse, period fixed | 6 | fixed at 686.98 d | 1.01 [0.88, 1.20] | 4.72 [4.20, 5.75] | 27/61 |
| Equant, period fixed | 7 | fixed at 686.98 d | 1.82 [1.49, 2.05] | 6.91 [5.35, 12.54] | 40/61 |
| Equant, period fixed, no light time (reference geometry as written) | 7 | fixed at 686.98 d | 1.81 [1.51, 2.05] | 6.95 [5.39, 12.57] | 45/61 |

The free ellipse implies a period of 686.91 days (a = 1.52358 AU) against the sidereal 686.98 days.
