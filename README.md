# KeplerBench

Artificial intelligence systems are increasingly expected to make scientific discoveries, and general relativity has been proposed as the test of whether they can take a conceptual leap of the highest order. KeplerBench argues for an earlier and simpler test that current systems have not passed. Kepler replaced two thousand years of circular astronomy with an ellipse and the Sun at one focus, and he added the equal-area law and the relation between orbital period and orbital scale. Those results gave Newton what the inverse-square law follows from. He worked from Tycho Brahe's sparse naked-eye records of where the planets appeared in the sky. KeplerBench gives a learner observations of that kind and asks whether it can propose a law as general as Kepler's, in whatever form, without being told the variables in which the law is simple. Simulated star systems with different masses, orbits and force laws then test whether the discovery procedure generalizes beyond the Solar System.

This repository is the software and data release that accompanies the paper *KeplerBench: A Benchmark for Scientific Discovery from Astronomical Observations*, accepted at the NeurIPS 2026 workshop Sim2Science: ML with Imperfect Scientific Models ([OpenReview](https://openreview.net/forum?id=RdErwlc7jJ)). It contains the benchmark, namely the observation contract, the synthetic generator with its world families, the route that rebuilds Tycho's Mars record locally, the scorers and the data-blind control. It also contains the evidence the paper reports, namely the pilot on Tycho's Mars declinations with its campaign and cutoff sensitivity analyses, the AI Feynman controls, and the end-to-end synthetic runs of the transfer and rollout tests. The sections below follow the paper and end with a map from each statement of the paper to the file that delivers it.

## The observational problem

Modern planetary mechanics begins with heliocentric position, velocity, orbital radius and orbital elements, which Kepler had only as rough inherited values: the Copernican arrangement, the periods and approximate orbital elements. What he lacked was the true orbit. Tycho observed the planets from a moving Earth and recorded their apparent positions on the celestial sphere at particular times. An observation in KeplerBench is therefore a time, the apparent direction of the planet, the apparent direction of the Sun or of a reference star, and metadata such as the instrument and an error estimate. In the historical record the Sun's direction is not sighted together with the planet: it comes from Tycho's solar theory, which Kepler himself had to correct. Heliocentric positions and velocities, the Sun-planet distance, the eccentricity, the semi-major axis, the orbital phase, and any assumption that a simple heliocentric state exists are withheld, because supplying them would already perform part of the discovery. KeplerBench withholds even the heliocentric frame from the data, so in this respect the task is harder than Kepler's own. The apparent motion is complicated, with retrograde loops as the standard example, so a flexible model may predict it accurately without recovering the structure beneath it. The intermediate representation is left open, and heliocentric coordinates, an equivalent coordinate system or an opaque neural state are judged only by the generality and the dynamics they support.

A benchmark built on a famous historical case cannot certify what a pretrained system already knows. Systems that claim historical rediscovery must therefore document and control their prior knowledge, and the benchmark enforces one such control in software. Every scored entry is also run on a data-blind copy of its input, described below, and earns no credit when that run matches its score.

## Three capabilities

| Capability | Minimal test | Evaluation restriction |
|---|---|---|
| Prediction | Predict held-out observations of the same system. | Standard held-out evaluation. |
| Global law | Freeze the shared structure and transfer it to an unseen system from `k` new observations. | The shared law is not relearned on the target. |
| Local law | Infer a fixed-dimensional state, remove the history, and apply one transition rule repeatedly under unseen conditions. | No history and no separate trajectory predictor after initialization. |

Ptolemaic astronomy is the historical reference for prediction, since a model may predict planetary appearances well without describing the motion in Keplerian or Newtonian terms. A Fourier expansion, an epicyclic construction or a high-capacity sequence model can pass that test. Passing it establishes predictive adequacy only, measured by the great-circle angle between the predicted and the observed direction. A global law must constrain a system it was not fitted to, so the prediction error on a new system after adaptation from `k` observations is reported as a function of `k`. The complete curve is the primary result, and its area against log `k` is the summary, averaged over held-out systems and seeds. Generality and sample efficiency are thereby measured together, and a stored table of known systems is penalized only on systems it has not seen. A local law evolves a present state through a reusable rule after the history is removed. Autonomous rollouts under new initial conditions and systems are scored by the angular error at fixed horizons and by the time to first exceed an error threshold. For a single body, an ellipse with the area law already implies an inverse-square central force, so the universality of a local law across bodies is testable only where several systems are available.

## Three sub-benchmarks

The capabilities are one dimension of the benchmark and the evidence is another. Each sub-benchmark fixes which observations a learner receives and which are held out.

The **historical Mars** sub-benchmark reconstructs, as closely as the record permits, the evidence available during Kepler's Mars investigation. Its current release is Tycho Brahe's Mars declinations, 923 readings between 1582 and 1600 as transcribed by Pafko from Dreyer's edition of the observation books and reduced to 340 epochs (distinct observation times, on 217 dates). The 254 epochs before 1594 are for training, and the 86 epochs of the 1594, 1595, 1596 and 1600 campaigns are held out. The record carries declination only, so the current release supports the prediction capability under temporal extrapolation and nothing beyond it; the sub-benchmark is intended to supply the discovery evidence for laws comparable to Kepler's first two. The transcription carries a copyright notice without a license, so `keplerbench fetch-historical` downloads it from its source and rebuilds the epoch table locally, and the split is committed without declinations. The reduction, the rights status, the known structure in the residuals and the provenance plan for the full historical release are in [`docs/historical.md`](docs/historical.md).

The **historical multi-planet** sub-benchmark is planned and will add evidence across the known planets. A relation inferred from Mars can then be tested on other planets, and a cross-system relation such as the third law can be inferred from a subset of planets and tested on a held-out one. The **synthetic worlds** sub-benchmark exists because historical data are vulnerable to memorization and provide only one Solar System. Each world is a planar central-force system in which an observer and a target body move independently about a central mass, observed through the same contract, and a world is drawn from a named family by a seed. The first family obeys inverse-square dynamics and varies the central mass, the initial conditions, the orbital geometry, the observer's orbit, the sampling and the noise. A second family also hides the exponent of the force law, so a learner that recovers the hidden force has detected the departure from observations alone. The generator, the contract and the parameter ranges of both families are in [`docs/synthetic.md`](docs/synthetic.md).

## Controls on prior knowledge and noise

The data-blind control runs every scored system a second time on a copy of the dataset in which the times, identifiers and split labels are kept and the observed quantities are permuted across the epochs of each split. The permutation keeps the marginal distribution of the observations and destroys their relation to time. A system whose score is carried by prior knowledge therefore scores the same on both inputs, whereas a system that extracts structure from the evidence does not. Both scores are reported, and the entry earns credit only when the data-blind run is worse than the entry by more than the sub-benchmark's noise floor. The floor is 2 arcmin for Tycho's record and the configured angular noise for a synthetic world, entries state a predictive uncertainty for every prediction, and residuals below the floor are not ranked against one another. The full protocol, with the contracts for the global-law and local-law tests and a statement of what the software automates today, is in [`docs/protocol.md`](docs/protocol.md).

## The pilot on Tycho's Mars record

The pilot asks whether fitting Tycho's record well says anything about predicting it in later years. We fitted seven predictors to the training years and scored them on the held-out campaigns, every fitted row with the Huber loss at 5 arcmin and every number with an epoch-bootstrap 95 percent interval. The oracle uses the modern orbits of Mars and Earth without fitting, so its residual is Tycho's measurement error. The fitted ellipse is Kepler's form of the law with six parameters and assumes a heliocentric orbit and the modern orbit of Earth, so it is a physics-supplied reference rather than a discovery method. The remaining rows carry no physics.

| Model | Type | Eff. dof | In sample (arcmin) | Held out (arcmin) |
|---|---|---:|---:|---:|
| Oracle (true orbit, no fitting) | reference | 0 | 2.32 [1.85, 2.60] | 2.59 [2.23, 3.06] |
| Ellipse fitted to Tycho (Keplerian) | physical law | 6 | 1.65 [1.41, 1.90] | 1.24 [0.96, 1.63] |
| Ptolemaic epicycles (25 terms) | flexible fit | 25 | 3.52 [2.88, 4.39] | 592.96 [383.31, 717.75] |
| Flexible curve fit (Gaussian process) | flexible fit | 79 | 1.22 [0.93, 1.63] | 829.46 [808.63, 834.67] |
| Sine-wave fit (ridge) | control | 145 | 5.16 [4.25, 6.10] | 1743.07 [1336.63, 2694.13] |
| Symbolic regression (AI Feynman) | control | -- | 616.99 [531.18, 637.02] | 1106.15 [1102.06, 1124.32] |
| Constant (training mean) | control | 1 | 717.86 [674.51, 777.41] | 971.47 [965.68, 995.84] |

The table is regenerated on the corrected reduction, which assigns each of Tycho's readings to the morning or the evening, excludes the 53 it cannot assign from the text, and reads the 1600 dates as Gregorian (`docs/historical.md`); the paper's printed Table 2 predates that correction, under which the fitted ellipse gave 2.66 and 13.31 arcmin and the oracle 3.95 and 3.48.

The models that fit the training years best predict the later years worst, and the fitted ellipse is the only fitted model that still tracks the planet. In-sample fit is therefore not evidence of law discovery, and the pilot does not itself establish that a law has been discovered, since the ellipse was supplied. On the corrected record the fitted ellipse does at least as well as the oracle held out (1.24 against 2.59 arcmin). Tycho's residuals still carry an altitude-dependent bias consistent with refraction and gross transcription errors, and declination alone leaves the orbit scale and the phase nearly interchangeable. These facts are why the benchmark fixes a noise floor and asks entries to state their uncertainty. The fitting code, the model-selection details of every row, the residual analysis and an acceptance suite that pins every printed number are in [`experiments/pilot/`](experiments/pilot/README.md), and the AI Feynman runs with their raw frontiers and scoring are in [`experiments/aifeynman/`](experiments/aifeynman/README.md).

## Using the software

KeplerBench requires Python 3.10 or newer and depends on NumPy alone. The extras add pandas and xlrd for Pafko's spreadsheet, SciPy for the pilot, Matplotlib for its figures, and pytest for the tests.

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -e '.[dev,historical,pilot]'

# synthetic worlds: generate, fit the baseline, score, and apply the data-blind control
keplerbench generate --output data/example_world.csv --seed 7
keplerbench generate --output data/world_a.csv --family inverse-square --seed 3
keplerbench baseline --data data/example_world.csv --predictions predictions.csv
keplerbench data-blind --input data/example_world.csv --output data/example_blind.csv --seed 0
keplerbench baseline --data data/example_blind.csv --predictions predictions_blind.csv
keplerbench evaluate-prediction --truth data/example_world.csv --predictions predictions.csv --data-blind-predictions predictions_blind.csv

# historical Mars: rebuild the table from its source, then score a prediction file
keplerbench fetch-historical
keplerbench data-blind --input data/historical/mars_declinations.csv --output data/historical/mars_blind.csv --seed 0
keplerbench evaluate-historical --predictions my_declinations.csv --data-blind-predictions my_declinations_blind.csv
```

The harmonic baseline addresses only the first capability and is built to fail outside its training window, since its period is the training span. Its held-out error on the default world is several thousand arcminutes, and it is a floor rather than a reference. An entry submits its predictions on the held-out split, the predictions of the same system on the data-blind copy, and the metadata of [`examples/submission.json`](examples/submission.json).

| Sub-benchmark | Prediction file columns | Scorer reports |
|---|---|---|
| Synthetic worlds | `time`, `planet_dir_x`, `planet_dir_y`, `planet_dir_z` at the test times | mean, median and 95th-percentile great-circle error, both scores and the data-blind verdict |
| Historical Mars | `epoch_index`, `declination_deg` and optionally `uncertainty_deg` at the held-out epochs | median absolute residual with its bootstrap interval, the breakdown by campaign, the coverage of the stated uncertainty, both scores and the data-blind verdict |

## Reproducing the paper

```bash
python -m pip install -e '.[dev,historical,pilot]'
keplerbench fetch-historical
python experiments/pilot/run_pilot.py
python experiments/pilot/make_table.py
pytest
```

The pilot runs every fit in about ten minutes on one CPU and writes `results.json`, from which `make_table.py` prints Table 2 with the campaign and horizon tables and the facts quoted in the text. The test suite includes a contract that asserts every printed number of Table 2 against the results. A rerun reproduces every printed digit except on the Gaussian-process row, where the held-out figures move by a hundredth of an arcmin between runs because of floating-point nondeterminism in the optimizers, as documented in the pilot README. The AI Feynman row needs its own environment because AI Feynman builds against `numpy.distutils`, and the recipe, the runs and their scoring are in [`experiments/aifeynman/README.md`](experiments/aifeynman/README.md).

## Where each statement of the paper lives

| The paper says | Delivered by |
|---|---|
| Code, data and documentation are in the repository (footnote 1) | this repository, mapped by this table |
| The data-blind control is enforced in software (Section 2) | `keplerbench data-blind`, the `--data-blind-predictions` option of both scorers, and the rule in [`docs/protocol.md`](docs/protocol.md) |
| Tycho's Mars declinations, 340 epochs on 217 dates, 254 before 1594 for training and 86 held out (Section 4) | `keplerbench fetch-historical`, the committed [`data/historical/mars_split.csv`](data/historical/mars_split.csv), and [`docs/historical.md`](docs/historical.md) |
| Seven predictors, their objectives, the AI Feynman settings, the selected expression and the bootstrap (Table 2, footnote 2) | [`experiments/pilot/`](experiments/pilot/README.md), [`experiments/aifeynman/`](experiments/aifeynman/README.md), and the regenerated [`experiments/pilot/TABLE2.md`](experiments/pilot/TABLE2.md) |
| The fit absorbs structure in Tycho's residuals that the release documents (Section 4) | the residual analysis in [`experiments/pilot/README.md`](experiments/pilot/README.md), each fact with its key in the results file |
| A noise floor per sub-benchmark, 2 arcmin for Tycho, and stated uncertainty (Section 4) | [`docs/protocol.md`](docs/protocol.md) and the `uncertainty_deg` column of `evaluate-historical` |
| The first synthetic family varies masses, initial conditions, geometry, observer, sampling and noise, and harder families hide the force exponent (Section 4) | `keplerbench.synthetic.FAMILIES`, tabulated in [`docs/synthetic.md`](docs/synthetic.md) |
| Data, split files and fitting code, with model-selection details (checklist items 4 and 6) | [`experiments/pilot/`](experiments/pilot/README.md) |
| Epoch-bootstrap intervals for every number (checklist item 7) | `experiments/pilot/make_table.py` regenerates them and `experiments/pilot/tests/test_table2_contract.py` pins them |
| The pilot runs in 612 seconds on one CPU and the AI Feynman control in 12 minutes (checklist item 8) | the provenance block of the pilot results and `experiments/aifeynman/runs/phases_20s/report.json` |
| Pafko's transcription is credited and not redistributed, and AI Feynman is used under its MIT license (checklist item 12) | the license section below and [`docs/historical.md`](docs/historical.md) |

## Repository layout

```text
src/keplerbench/            package and command-line interface
src/keplerbench/historical  fetch-and-reduce route and the historical scorer
src/keplerbench/blind.py    data-blind copies of a dataset
data/historical/            committed split of the Mars epochs, without declinations
data/schemas/               machine-readable public data contract
docs/protocol.md            three capabilities, data-blind control, noise floor, what is automated
docs/historical.md          historical Mars: source, rights, reduction, split, provenance plan
docs/synthetic.md           synthetic worlds: generator, families with their ranges
experiments/pilot/          Table 2: fitting code, results summary, acceptance suite,
                            campaign and cutoff sensitivity
experiments/synthetic_demo/ reference entries and end-to-end runs of the transfer and
                            rollout tests, with figures and committed results
experiments/aifeynman/      the AI Feynman controls: scripts, raw frontiers, scoring
examples/                   example submission metadata
tests/                      package tests
```

## Status, provenance and license

Version 0.3.0 automates the prediction test on both released sub-benchmarks, the data-blind control, the noise-floor rule, the synthetic generator with two families, the historical fetch-and-reduce route, the global-law transfer harness (`keplerbench.transfer`) and the local-law rollout harness with its window-consistency check (`keplerbench.rollout`). Reference entries exercising every test end to end, with the data-blind control applied, are in [`experiments/synthetic_demo/`](experiments/synthetic_demo/README.md). Evaluator-private world suites and the multi-planet historical release are the next steps, as the paper's conclusion says. Generated datasets record their seed and world parameters in a sidecar file, and the generator is deterministic for a fixed seed. The historical table is rebuilt from its source with a reported checksum, every pilot fit is seeded, and the results file records the library versions, the seeds and the wall time. The package makes no network call except the explicit `fetch-historical` download, and continuous integration runs the tests on every push without fetching the source file.

Citation metadata are in [`CITATION.cff`](CITATION.cff). The code and documentation are released under the MIT License, and AI Feynman is used under its MIT license. Tycho's observations are public domain, whereas Pafko's transcription of them carries a copyright notice without a license, so it is fetched from its source rather than redistributed, and no committed file carries declination values derived from it.
