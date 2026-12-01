# Historical sub-benchmarks

## What is available now: Tycho's Mars declinations

The historical Mars sub-benchmark currently consists of Tycho Brahe's Mars
declinations, 923 readings between 1582 and 1600 printed in Dreyer's edition of
the *Opera Omnia* (vols. X to XIII, Copenhagen 1923 to 1926). The observations
are public domain. The machine-readable transcription is Wayne Pafko's
spreadsheet (https://www.pafko.com/tycho/observe.html, 2000), which carries the
notice "Copyright 2000, Wayne Pafko" and no license. The repository therefore
does not redistribute the spreadsheet or any table of declination values derived
from it. Instead,

```bash
pip install 'keplerbench[historical]'
keplerbench fetch-historical
```

downloads the spreadsheet from the source site into `~/.cache/keplerbench/`,
reports its SHA-256 (the copy used for the paper hashes to
`0e1c95d3e61514a5d4120a56988801b13c31be32cb69ec51603b23fab6b2e845`), and rebuilds
`data/historical/mars_declinations.csv` locally with the reduction and split
used in the paper's pilot, together with a sidecar
`mars_declinations.meta.json` that records the source checksum, the reduction
counts and the split, and no declinations. The committed file
`data/historical/mars_split.csv` lists the 356 epochs by Julian day with their
split label and no declinations, so the split is fixed and checkable without
the source file.

### Reduction

- Rows with a finite day count (column 14, "days since 1 AD") and a finite
  declination (column 20, degrees) are kept.
- The stamped Julian day is column 14 plus 1721048.0. This reproduces the
  written Julian-calendar date at Pafko's hour and minute (columns 12 and 13);
  Pafko's decimal-date column applies the Gregorian shift twice and runs about
  ten days late, so it is not used. The whole-day convention was checked
  against unfitted modern orbital elements, whose residual is minimized at
  zero shift by more than a factor of ten.
- Pafko's day count reads every written hour as an hour after midnight, but
  most of Tycho's hours are evening hours counted from noon ("H.6 M.14" is
  usually 18:14). Each reading therefore gets a morning or evening assignment,
  a shift of -12, 0, +12 or +24 hours, from its Day and Time strings (columns
  2 and 3) and Pafko's hour (rule and evidence below).
- Repeat readings at one timestamp become their median, and timestamps whose
  readings spread by more than one degree are dropped (four groups).
- Result: 356 epochs, one per distinct observation time, on 230 civil dates
  and 228 noon-to-noon nights. Training is everything before Julian-calendar
  1 January 1594 (268 epochs on 174 dates); the 88 epochs of the 1594, 1595,
  1596 and 1600 campaigns (5, 56, 20 and 7 epochs, on 56 dates) are held out.
  Minutes are present in the Time string of most readings but Pafko's minute
  column is empty for 759 of the 894 timed readings, so an epoch groups the
  readings of one written hour.

### Morning and evening

The rule, applied per reading in this order (`assign_time_shifts` in
`keplerbench.historical.tycho`):

1. No hour in column 12: kept as stamped (00:00 of the written date), since
   there is no written hour to correct.
2. Morning marker (MANE, A.M.): kept; an hour of 12 or more is counted from
   the previous noon and moves 12 hours earlier.
3. Evening marker (VESPERI, AD VESPERAS, P.M., but not P.M.N.): +12 hours.
4. Unmarked, hour 6 or more: +12 hours.
5. Unmarked, hour 5 or less, with an unmarked reading of hour 6 or more under
   the same written date at most two clock hours later (an evening session
   that starts in twilight): +12 hours.
6. Unmarked, hour 5 or less, with an unmarked reading of hour 6 or more
   elsewhere under the same written date: +24 hours, because Tycho dated a
   night by its evening (noon to noon) and returned to hours after midnight
   once past it.
7. Unmarked, hour 5 or less, otherwise: kept (morning of the written date).
8. Visibility veto, unmarked readings only: if the assignment puts Mars below
   the horizon of Hven while the stamped time does not, the stamped time is
   kept. The check uses a low-precision mean-element ephemeris and decides
   only whether Mars was up, a degree-level question with a wide margin (the
   vetoed readings have Mars at least 8 degrees up at the stamped time and at
   least 3.7 degrees down after the shift). It applies to 23 readings at
   hours 6 to 8 on autumn and winter mornings when Mars was a morning object,
   which no text marker identifies.

Evidence, at reading level, against the unfitted modern elements of the pilot
oracle (median absolute residual in arcmin, gross errors above 60 arcmin
excluded). The raw columns score each candidate shift directly. The oracle
itself drifts by several arcmin from season to season (about +6 in May 1591,
about -4.5 in August 1593), which is the size of a half-day effect, so the
anchored columns subtract from each reading the median residual of the
marked readings (as assigned) within 30 days, itself excluded, and are
computed where at least three such readings exist. The last column is the
fraction of readings with Mars above the horizon at the assigned time.

| Rule | Readings | Assigned | Raw -12 h | Raw 0 | Raw +12 h | Raw +24 h | Anchored n | Anchored -12 h | Anchored 0 | Anchored +12 h | Anchored +24 h | Mars up |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| morning marker | 189 | 0 | 2.76 | **2.35** | 4.83 | 6.99 | 185 | 2.67 | **0.57** | 2.71 | 4.43 | 0.99 |
| morning marker, hour 12 or more | 5 | -12 h | 6.05 | 8.09 | 10.14 | 12.20 | 4 | **0.66** | 2.70 | 4.75 | 6.81 | 1.00 |
| evening marker | 324 | +12 h | 5.10 | 3.29 | **2.27** | 2.78 | 314 | 3.76 | 2.02 | **0.69** | 1.82 | 1.00 |
| unmarked, hour 6 or more | 277 | +12 h | 6.57 | 4.62 | **2.23** | 4.79 | 215 | 4.86 | 2.90 | **1.15** | 2.37 | 1.00 |
| unmarked, kept by the visibility veto | 23 | 0 | 5.38 | **1.34** | 6.92 | 12.92 | 17 | 4.60 | **1.27** | 4.79 | 9.43 | 1.00 |
| unmarked, hour 5 or less, contiguous with the evening | 13 | +12 h | 5.98 | 2.85 | **0.56** | 3.68 | 12 | 6.65 | 3.52 | **0.39** | 2.97 | 1.00 |
| unmarked, hour 5 or less, after the evening of the same date | 33 | +24 h | 5.38 | 3.24 | 2.36 | **1.93** | 18 | 7.78 | 5.34 | 2.39 | **0.69** | 1.00 |
| unmarked, hour 5 or less, alone | 30 | 0 | 5.13 | 3.47 | 2.62 | 2.02 | 22 | 1.53 | **0.80** | 2.22 | 3.57 | 0.97 |
| no hour | 29 | 0 | 7.93 | **2.01** | 5.03 | 7.57 | 8 | 10.12 | 3.62 | 3.57 | 5.48 | 0.45 |

Every branch with a shift is chosen by the anchored residual and agrees with
the visibility of Mars; +12 hours on an unmarked hour of 1 to 5 would put
most of those readings in daylight. The weakest branch is the last unmarked
one: the anchored residual (22 readings) favours the stamped morning, while
the raw residual of the eight readings of July 1593 with no marked reading
within 30 days leans towards +24 hours, so those eight remain uncertain by
a day. The readings without an hour are left at 00:00 of the written date;
for the few marked as evening this is most of a day early, and nothing in
the record says by how much. Over all 923 readings the raw median falls from
3.41 arcmin as stamped to 2.26 as assigned.

The previous release, which read every hour as a morning hour, had 354
epochs on 223 written dates. The assignment moves the stamped times of most
epochs, splits three groups in which a morning and an evening reading of the
same written hour had been merged, and merges one pair in which an hour 13
and an hour 1 of the same night had been kept apart. No reading crosses the
1594 split.

### What the record contains

The declination is one coordinate of the apparent direction from Earth. The
transcription has no right ascension (two rows carry one inside the quoted
text), no Sun direction, and no reference-star distances, so this sub-benchmark
supports the prediction capability under temporal extrapolation and nothing
beyond it. Tycho's repeat readings scatter by about 0.5 arcmin within a night,
and the record's noise floor is taken as 2 arcmin.

### Known structure in the residuals

Against unfitted modern orbital elements the record has a median residual of
about 2.4 arcmin, an altitude-dependent bias consistent with refraction
(Spearman rho of -0.17 between residual and transit altitude), 18 gross errors
above 60 arcmin, and a 1600 tail that both the modern elements and the fitted
orbit miss by 22 to 73 arcmin. A six-parameter Keplerian orbit fitted to the
training years does slightly better than the unfitted modern elements on the
held-out years (1.33 against 2.81 arcmin); with declination alone, the orbit
scale and the phase are nearly interchangeable (their fitted values correlate
at 0.98). Before the morning and evening assignment of the reduction, the
fitted orbit trailed the modern elements held out (13.31 against 3.48 arcmin);
that gap was the 12 hour timestamp error. These facts are the reason the paper fixes a
noise floor and asks entries to state their uncertainty. Each of them is
computed by the pilot and documented, with the key of the results file that
holds it, in [`../experiments/pilot/README.md`](../experiments/pilot/README.md).

### Scoring an entry

An entry predicts the declination at the held-out epochs and writes a CSV with
`epoch_index`, `declination_deg` and, optionally, `uncertainty_deg`. Then

```bash
keplerbench evaluate-historical --predictions predictions.csv
keplerbench data-blind --input data/historical/mars_declinations.csv --output data/historical/mars_blind.csv --seed 0
keplerbench evaluate-historical --predictions predictions.csv --data-blind-predictions predictions_blind.csv
```

report the median absolute residual with its bootstrap interval, the campaign
breakdown, the coverage of the stated uncertainty, and, with the predictions
of the same system run on the data-blind copy, both scores and the verdict of
the data-blind rule at the 2 arcmin floor.

## Provenance plan for the full historical release

There is no single table that can be identified without qualification as "the
data Kepler used." The full historical release will therefore distinguish

- direct observations;
- quantities available in contemporary tables or sources;
- values derived during Kepler's investigation; and
- modern reductions introduced by the benchmark maintainers.

Every released record will carry a source identifier, page or table reference
where possible, transcription status, units, calendar convention, uncertainty
notes, and a transformation log. Original and normalized forms will be retained
side by side. Modern heliocentric states and orbital elements will not appear in
the learner-facing table. Records will be published only once each has a
traceable source and a documented rights status; the Mars declinations above are
the first instance of that rule.
