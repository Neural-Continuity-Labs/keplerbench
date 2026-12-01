# The historical Mars pilot (Table 2 of the paper)

The pilot asks a narrower question than discovery, namely whether fitting Tycho's Mars declinations well says anything about predicting them in later years. Seven predictors are fitted to the 254 epochs before 1594 and scored on the 86 epochs of the 1594, 1595, 1596 and 1600 campaigns. This directory holds the code that produced every number in Table 2 and in the pilot paragraphs of the paper, the acceptance tests that pin those numbers, and the details of how each model was fitted and selected. The AI Feynman row is produced in [`../aifeynman/`](../aifeynman/README.md) and is documented there.

## Reproducing

```bash
pip install -e '.[dev,historical,pilot]'
keplerbench fetch-historical
python experiments/pilot/run_pilot.py
python experiments/pilot/make_table.py
python experiments/pilot/make_figure.py
pytest experiments/pilot/tests
```

The first two commands install the package and rebuild `data/historical/mars_declinations.csv` with its sidecar. The pilot then runs every fit in about ten minutes on one CPU and writes `results.json`. From that file, `make_table.py` prints Table 2 with the campaign and horizon tables and the facts quoted in the paper, and `make_figure.py` draws the figures when the `figures` extra is installed. The acceptance suite then checks the run, including the Table 2 contract. `results.json` is not committed because three of its blocks are per-epoch arrays from which declination values derived from Pafko's transcription could be reconstructed. `results_summary.json`, the same file without those arrays, and `TABLE2.md`, the regenerated table, are committed so that the numbers can be read without running anything.

## The seven rows

| Row in Table 2 | Key in `results.json` | What is fitted | Objective |
|---|---|---|---|
| Oracle (true orbit, no fitting) | `robust_huber.models.modern_unfitted` | nothing, the modern mean elements of Mars at the reference epoch with Earth from the Meeus solar theory | none |
| Ellipse fitted to Tycho (Keplerian) | `robust_huber.models.kepler6` | six orbital elements of Mars, with Earth's orbit fixed | Huber loss, scale 5 arcmin, training epochs |
| Ptolemaic epicycles (25 terms) | `robust_huber.models.epicycle_K25_saturated` | 25 coefficients of a truncated Fourier series on the sidereal and synodic frequency lattice | Huber loss, scale 5 arcmin, training epochs |
| Flexible curve fit (Gaussian process) | `robust_huber.models.gp_quasiperiodic` | seven kernel hyperparameters of a quasi-periodic Gaussian process | marginal likelihood on the training epochs, robustified as described below |
| Sine-wave fit (ridge) | `robust_huber.models.frequency_lattice_ridge_control` | 145 coefficients on the full frequency lattice | ridge regression with the penalty chosen on the last fifth of the training window |
| Symbolic regression (AI Feynman) | `../aifeynman/runs/phases_20s/scored_phases.json` | an expression in the sidereal and synodic phases | AI Feynman's own Pareto criterion, with the lowest training error reported |
| Constant (training mean) | `robust_huber.models.control_mean` | one location | Huber location estimate of the training declinations |

The rows the paper omits are in the same file. They are the seven-parameter Keplerian fit with a free mean motion (`kepler7_free_n`), the epicycle model at the cross-validated order (`epicycle_cv_selected`), a pure-periodic Gaussian process without a time envelope (`gp_pure_periodic_control`), and, under `models`, every family refitted by ordinary least squares. The least-squares arm is an ablation rather than a result, because 99 percent of the training sum of squares comes from the 15 training epochs with gross transcription errors, so that objective mostly measures how far a model bends towards those epochs.

## How each model is fitted and selected

### Data and time convention

The pilot reads the table rebuilt by `keplerbench fetch-historical` through `pilot_data.py`. The reference epoch `jd_ref` is the median training Julian day, and time enters every model in days from it. Pafko's day count is taken as the time convention, and that choice is decided rather than assumed. The residual of the unfitted oracle is recomputed with every timestamp shifted by -10, -1, -0.5, 0, +0.5, +1 and +10 days (`data.shift_decision_table`). The unshifted convention wins, at 2.41 arcmin against 3.91 and 4.24 for the half-day shifts and more than 48 for the ten-day ones. The half-day rows were added with the morning and evening assignment of the reduction (`docs/historical.md`): before it, every written hour was read as a morning hour although most of Tycho's hours are evening hours, and a test with whole-day shifts only could not see that 12 hour error. The reduction also excludes 53 readings whose time of day the text cannot decide and moves the Gregorian dates of 1600 ten days earlier. All numbers in this file are from the corrected reduction; the paper's printed Table 2 predates it.

### Loss

Every fitted row in Table 2 uses the Huber loss with a scale of 5 arcmin, just above the 2 to 4 arcmin residuals that honest observations leave against a good orbit (repeat readings at one time scatter by only about 0.3 arcmin), so honest observations enter quadratically and gross errors linearly. Nothing is deleted for the headline. Linear models are fitted by iteratively reweighted least squares (IRLS), the Keplerian model passes the loss to `scipy.optimize.least_squares`, and the Gaussian process is robustified as described in its own paragraph.

### Oracle

The oracle evaluates the approximate mean elements of Mars published by the Jet Propulsion Laboratory, given as values at J2000 with rates per Julian century, at `jd_ref`. Earth comes from the low-precision solar theory of Meeus. Both are referred to the equatorial J2000 frame and precessed to the equator of date, light time is included, and the model is geocentric, since the neglected diurnal parallax from Hven stays below 0.39 arcmin. The oracle is never fitted.

### Keplerian ellipse

The elements are the semi-major axis, the eccentricity, the inclination, the longitude of the node, the argument of perihelion and the mean anomaly at `jd_ref`, with the mean motion following Kepler's third law. A seven-parameter variant frees the mean motion. The bounds are wide, and because the angular bounds span more than a revolution, angular spreads across restarts are wrapped before they are reported. The fit runs `scipy.optimize.least_squares` with the trust-region reflective method from 61 starts, namely the modern elements and 60 seeded random starts (seed 7). The modern start is declared as prior knowledge, and a blind run of 60 random starts without it (seed 21, `knowledge_budget.ablation.huber`) reaches the same optimum, so the result does not depend on it. The standard errors and the correlation matrix come from the Huber-weighted Gauss-Newton normal matrix, and the strongest correlation, between the semi-major axis and the mean anomaly at 0.982, is the identifiability evidence quoted in the paper.

### Epicycles

The frequency lattice contains every combination of the sidereal and synodic frequencies, n1 f_sid + n2 f_syn, with |n1| + |n2| at most 8, a positive frequency and a period of at least 25 days, with duplicates removed. The sidereal period is 686.9800 days and the synodic period 779.9361 days, and because their sum is the annual frequency, the lattice is the deferent-plus-epicycle family and its harmonics. Frequencies are ordered by greedy forward selection on the training window under the Huber cost, and a model with K terms uses the constant plus the first (K - 1) / 2 frequencies. The order K is chosen inside the training span only, by two selectors with the median absolute validation residual as the criterion. Forward chaining fits before a cut and validates on the next 20 percent of the training span, at five cuts from 50 to 90 percent, and blocked five-fold cross-validation is run for comparison. The two selectors disagree, K = 3 by forward chaining against K = 25 by blocked folds (`robust_huber.epicycle_cv`). Table 2 reports the saturated K = 25 because it is the member of the family that fits the training years best, which is the question the pilot asks. The forward-chaining K = 3 gives 141.51 arcmin in sample and 677.89 held out, and the blocked folds select the saturated K = 25 itself, so the held-out failure does not depend on the selector.

### Gaussian process

The kernel is the sum of two quasi-periodic components, one at the sidereal and one at the synodic period. Each component is an amplitude times a periodic exponential-sine-squared factor times a squared-exponential time envelope, and white noise is added, which gives seven hyperparameters (`hyperparams` in the entry). They are fitted by type II maximum likelihood from eight seeded starts (seed 20260829), each optimized by L-BFGS-B and then by Powell's method, and the best marginal likelihood is kept, with a negative log likelihood of -1181.54. An interpolating process cannot see an outlier in its own residual, so the fit is robustified by the closed-form leave-one-out residuals, which drive an IRLS loop on the per-point noise with Huber weights at 5 arcmin. Capacity is reported as the effective degrees of freedom trace(K (K + S)^-1) on the training epochs, 79.0.

### Ridge

The design matrix is the full lattice with 145 coefficients. The penalty is chosen from 40 log-spaced values between 1e-6 and 1e8 by the median absolute residual on the last fifth of the training window, and the model is then refitted on all training epochs. This row and the pure-periodic process are training-only extrapolation controls rather than matched Huber fits, and they are labelled as such in the results file.

### Constant

The constant is the Huber location of the training declinations, and its least-squares twin is the plain mean.

## Statistics

The statistic is the median absolute residual in arcmin. Intervals are percentile bootstraps of the median over epochs within each split, 10,000 resamples with seed 20260829, with the generator seeded inside each call so that an interval does not depend on what was computed before it. A median is quoted only on at least ten epochs, and below that the sorted absolute residuals are listed, which is why the 1594 and 1600 campaigns and the third horizon bucket appear as lists. Held-out horizons are measured from the last training epoch in synodic periods, 0 to 780, 780 to 1560 and 1560 to 2340 days, with 69, 10 and 7 epochs. Paired comparisons report the Hodges-Lehmann shift of the paired absolute residuals with a paired bootstrap interval and a two-sided sign test (`headline.paired_tests`). Fitting variability is not in the intervals, because every row is one fitted run.

The AI Feynman row was scored with the same statistic but with 2,000 resamples and seed 23, and under this file's procedure its intervals would be [531.18, 641.38] in sample and [1101.71, 1120.87] held out. The synodic period given to AI Feynman, 779.94 days, differs from the lattice value in the fourth decimal.

## Structure in Tycho's residuals

The paper refers to structure in Tycho's residuals that the release documents. The facts below are the ones it means, each with the key of the results file that holds it.

Gross errors are the first. Sixteen of the 340 epochs differ from the oracle by more than 60 arcmin, all of them in training and 9 of them sign flips (`data.gross_error_census`). A training-window smoothness detector flags 11 epochs with a precision of 1.0 and a recall of 0.688 (`data.outlier_detector`), and it is used as a census and a robustness check but never applied to the headline. Deleting the flagged epochs moves the Keplerian fit from 1.65 and 1.24 to 1.52 and 3.22 arcmin (`deletion_robustness_check`).

Altitude is the second. Transit altitudes run from 6.1 to 61.4 degrees, and the residual against the oracle has a Spearman correlation of -0.189 with altitude, with p = 6.4e-4 (`refraction_analysis`). The median signed residual shifts by 2.36 arcmin between the two windows, and a robust linear altitude term fitted on the training window reproduces 0.69 arcmin of that shift. Correcting every declination with the term and refitting changes the held-out Keplerian median from 1.24 to 1.36 arcmin.

Campaigns are the third. The held-out window is three campaigns and a tail with 4, 55, 20 and 7 epochs (`headline.by_campaign`). The 1595 campaign carries the aggregate, 1.12 arcmin for the Keplerian fit against the oracle's 2.85, the 1596 campaign gives 1.14 against 1.16, and in the 1600 tail the fit misses by 4.6 to 8.9 arcmin against the oracle's 1.5 to 5.6.

A known-truth injection test separates these effects from identifiability. Declinations generated from the modern orbit on Tycho's own epochs are recovered exactly. Adding the fitted altitude term, the observed gross-error vector and Gaussian noise of 2 arcmin leaves the held-out error against the truth at 2.44 arcmin, and injecting the full observed residual vector gives 2.14 against the truth and reproduces the real 1.24 against the observations (`synthetic_observation_physics`). Before the morning and evening assignment the real held-out error was 13.31 arcmin and only the full residual vector reproduced it; that unmodelled component was the 12 hour timestamp error.

Degeneracy is the last. With declination alone, the semi-major axis and the mean anomaly at epoch correlate at 0.982 in the fitted covariance (`robust_huber.models.kepler6.degeneracy`), which is the sense in which the paper says that declination alone leaves the orbital period weakly determined. The fitted ellipse nevertheless implies a period of 686.91 days against the sidereal 686.98.

## Period control

`run_period_control.py` answers a reviewer's question, whether the ellipse's held-out error comes from its period. It refits, on the same training epochs, under the same Huber loss and from one prior-knowledge start plus 60 seeded random starts (seed 7), the Table 2 ellipse (period from a), the same ellipse with the mean motion fixed to the sidereal period of 686.98 days, and an eccentric circle with an equant at the same fixed period (seven parameters, the geometry of the paper's figure script, with light time). It scores them with the Table 2 bootstrap and writes `period_control.json` and `period_control.md`. The free ellipse gives 1.65 [1.41, 1.90] in sample and 1.24 [0.96, 1.63] held out, the fixed-period ellipse 1.01 [0.88, 1.20] and 4.72 [4.20, 5.75], and the equant 1.82 [1.49, 2.05] and 6.91 [5.35, 12.54]. Fixing the period does not help the ellipse held out: its fitted scale moves to 1.5254 AU and its held-out residual acquires a median signed offset of 4.54 arcmin.

## Runtime, environment and reproduction precision

The current numbers were produced in 403 s on one CPU with Python 3.14.6, NumPy 2.4.2 and SciPy 1.17.1, and the provenance block of the results file records the versions, the seeds and the wall time of any run.

Every fit is seeded. Before the timestamp correction a rerun reproduced every printed digit of Table 2 except on the Gaussian-process row, whose held-out figures moved by 0.01 arcmin, and the unmodified private pipeline showed the same wobble, so it is not introduced by this port. It is floating-point nondeterminism in the optimizers, since the marginal-likelihood search and the trust-region fits both go through LAPACK. The affected quantity is an extrapolation that sits three orders of magnitude above the noise floor, where a relative change of 1e-5 is a hundredth of an arcmin. Every other row, every interval and every quoted fact reproduce to the printed precision, and the contract test therefore allows 2e-5 relative on top of half a unit in the last printed decimal. On the corrected table, the refit at the 1594 cutoff in `run_cutoff_sensitivity.py` reproduces every row of `TABLE2.md` within the contract tolerance.

The suite in `tests/` pins the calendar, the ephemeris, the frames and units, the split, the outlier census, the synthetic known-truth recovery of the fitter, the results contract, and every number of Table 2. Tests that read Pafko's spreadsheet use the local copy fetched by `keplerbench fetch-historical` and skip without it.

## Files

| File | What |
|---|---|
| `pilot_data.py` | loader for the rebuilt table, with the training-window gross-error detector |
| `ephem.py` | calendar, solar theory, precession, Kepler's equation, the modern elements |
| `models.py` | the model families and their fitters |
| `run_robust.py` | the Huber machinery |
| `run_pilot.py` | the single entry point, which writes `results.json` |
| `run_cutoff_sensitivity.py` | refits at the cutoffs 1592 to 1595, which writes `cutoff_sensitivity.json` and `cutoff_sensitivity.md` |
| `run_period_control.py` | the fixed-period ellipse and equant control, which writes `period_control.json` and `period_control.md` |
| `make_table.py` | Table 2 and the other tables from the results, which writes `TABLE2.md` and `results_summary.json` |
| `make_figure.py` | figures from `results.json` |
| `tests/` | the acceptance suite, with thresholds in `tests/constants.py` |
