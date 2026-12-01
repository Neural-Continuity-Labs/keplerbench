# Period control: ellipse with fixed period and circle with equant

Median absolute residual in arcmin on Tycho's Mars declinations, 268 training and 88 held-out epochs, with epoch-bootstrap 95 percent intervals (10,000 resamples, seed 20260829). Every model is fitted under the Huber loss at 5 arcmin from one prior-knowledge start and 60 random starts (seed 7). Written by `run_period_control.py`.

| Model | Parameters | Period | In sample (arcmin) | Held out (arcmin) | Starts at optimum |
|---|---:|---|---:|---:|---:|
| Ellipse, period from a (Table 2 row) | 6 | third law from the fitted a | 1.59 [1.41, 1.88] | 1.33 [1.07, 1.72] | 8/61 |
| Ellipse, period fixed | 6 | fixed at 686.98 d | 1.10 [0.99, 1.28] | 5.32 [4.12, 6.54] | 23/61 |
| Equant, period fixed | 7 | fixed at 686.98 d | 1.76 [1.51, 2.05] | 11.87 [6.65, 13.74] | 42/61 |
| Equant, period fixed, no light time (reference geometry as written) | 7 | fixed at 686.98 d | 1.76 [1.53, 2.07] | 11.92 [6.70, 13.81] | 41/61 |

The free ellipse implies a period of 686.90 days (a = 1.52358 AU) against the sidereal 686.98 days.
