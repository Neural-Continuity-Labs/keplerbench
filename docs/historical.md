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
`data/historical/mars_split.csv` lists the 340 epochs by Julian day with their
split label and no declinations, so the split is fixed and checkable without
the source file.

### Reduction

- Rows with a finite day count (column 14, "days since 1 AD") and a finite
  declination (column 20, degrees) are kept.
- The stamped Julian day is column 14 plus 1721048.0. This reproduces the
  written Julian-calendar date at Pafko's hour and minute (columns 12 and 13);
  Pafko's decimal-date column applies the Gregorian shift twice and runs about
  ten days late, so it is not used.
- Dates written from 1598 on are Gregorian and move 10 days earlier (calendar,
  below).
- Pafko's day count reads every written hour as an hour after midnight, but
  most of Tycho's hours are evening hours counted from noon ("H.6 M.14" is
  usually 18:14). Each reading therefore gets a morning or evening assignment,
  a shift of -12, 0, +12 or +24 hours, from its Day and Time strings (columns
  2 and 3), Pafko's hour and the structure of the written dates, or is
  excluded when these cannot decide it (rule and check below).
- Repeat readings at one timestamp become their median, and timestamps whose
  readings spread by more than one degree are dropped (three groups).
- Result: 870 of the 923 readings are kept, 53 are excluded as of ambiguous
  time of day, and the kept readings form 340 epochs, one per distinct
  observation time, on 217 civil dates and 215 noon-to-noon nights. Training
  is everything before Julian-calendar 1 January 1594 (254 epochs on 163
  dates); the 86 epochs of the 1594, 1595, 1596 and 1600 campaigns (4, 55, 20
  and 7 epochs, on 54 dates) are held out. Minutes are present in the Time
  string of most readings, but Pafko's minute column is empty for 759 of the
  894 timed readings, so an epoch groups the readings of one written hour.

### Calendar

Denmark kept the Julian calendar until 1700, so the observations from Hven
are Julian dates. Tycho left Denmark in 1597 and observed in Bohemia
(Benatky, then Prague) from 1599, and Bohemia had used the Gregorian calendar
since 1584, so the dates written there are Gregorian. Pafko's day count
converts every written date as Julian. Every written date from 1598 on is
therefore moved 10 days earlier before the Julian day is formed. The release
has no observations from 1597 to 1599, so the rule moves exactly the seven
readings of 1600. The rule is set by the observing place alone. After the
fact, the unfitted modern elements agree with it: the absolute residual of
the seven readings falls from 22 to 73 arcmin to 1.5 to 5.6.

### Morning and evening

The rule (`assign_time_shifts` in `keplerbench.historical.tycho`) uses the
text, the hour, the written date and the stamped times of the other
readings, and no ephemeris:

1. No hour in column 12: kept as stamped (00:00 of the written date), since
   there is no written hour to correct.
2. Morning marker (MANE, A.M.): kept; an hour of 12 or more is counted from
   the previous noon and moves 12 hours earlier.
3. Evening marker (VESPERI, AD VESPERAS, P.M., but not P.M.N.): +12 hours.
4. Unmarked, hour 9 or more: +12 hours. No morning-marked reading has an hour
   from 8 to 11.
5. Unmarked, hours 6 to 8, where Tycho observed both in the morning and in
   the evening: +12 hours if the same written date has an unmarked reading of
   hour 9 or more (one evening session). Otherwise the marked readings at
   hours 5 to 8 within 30 days decide: all morning, kept; all evening, +12
   hours. With none, or with both kinds, the reading is excluded.
6. Unmarked, hour 5 or less, with an evening reading of rule 4 or 5 under the
   same written date at most two clock hours later (a session that starts in
   twilight): +12 hours.
7. Unmarked, hour 5 or less, with such an evening reading elsewhere under the
   same written date: +24 hours, because Tycho dated a night by its evening
   (noon to noon) and returned to hours after midnight once past it.
8. Unmarked, hour 5 or less, with an excluded reading of hours 6 to 8 under
   the same written date: excluded. Otherwise kept (morning of the written
   date).

The excluded readings are counted in the sidecar
(`n_ambiguous_time_of_day`) and in `time_assignment`.

### Check of the rule after the fact

The rule was not tuned per reading on any ephemeris. As a check of the whole
rule, the table below scores every branch against the unfitted modern
elements of the pilot oracle (median absolute residual in arcmin at reading
level, gross errors above 60 arcmin excluded) for each candidate shift. The
oracle drifts by several arcmin from season to season (about +6 in May 1591,
about -4.5 in August 1593), which is the size of a half-day effect, so the
anchored columns subtract from each reading the median residual of the
marked readings (as assigned) within 30 days, itself excluded, where at least
three exist. The last column is the fraction of readings with Mars above the
horizon of Hven at the assigned time.

| Rule | Readings | Assigned | Raw -12 h | Raw 0 | Raw +12 h | Raw +24 h | Anchored n | Anchored -12 h | Anchored 0 | Anchored +12 h | Anchored +24 h | Mars up |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| morning marker | 189 | 0 | 2.76 | **2.35** | 4.83 | 6.99 | 185 | 2.67 | **0.57** | 2.71 | 4.43 | 0.99 |
| morning marker, hour 12 or more | 5 | -12 h | 6.05 | 8.09 | 10.14 | 12.20 | 4 | **0.66** | 2.70 | 4.75 | 6.81 | 1.00 |
| evening marker | 324 | +12 h | 5.06 | 3.29 | **2.27** | 2.78 | 314 | 3.76 | 2.02 | **0.69** | 1.82 | 1.00 |
| unmarked, hour 9 or more | 137 | +12 h | 4.79 | 4.42 | **3.10** | 4.14 | 119 | 4.15 | 2.16 | **1.29** | 2.58 | 0.99 |
| unmarked, hours 6 to 8, evening session of the same date | 25 | +12 h | 5.51 | 3.83 | 2.52 | 1.33 | 25 | 3.83 | 2.37 | **0.66** | 1.30 | 0.96 |
| unmarked, hours 6 to 8, campaign observed in the evening | 67 | +12 h | 8.94 | 3.48 | **1.42** | 6.26 | 65 | 11.08 | 5.33 | **0.83** | 2.98 | 1.00 |
| unmarked, hours 6 to 8, campaign observed in the morning | 20 | 0 | 4.03 | **1.17** | 6.84 | 12.26 | 14 | 3.46 | **1.09** | 3.79 | 6.60 | 1.00 |
| unmarked, hour 5 or less, contiguous with the evening | 12 | +12 h | 5.98 | 2.85 | **0.52** | 3.63 | 12 | 6.65 | 3.52 | **0.39** | 2.97 | 1.00 |
| unmarked, hour 5 or less, after the evening of the same date | 30 | +24 h | 5.05 | 2.94 | 2.24 | **1.91** | 15 | 5.37 | 3.75 | 2.12 | **0.47** | 1.00 |
| unmarked, hour 5 or less, no evening that date | 32 | 0 | 5.18 | 3.54 | 2.52 | 2.18 | 24 | 1.68 | **0.95** | 2.36 | 3.45 | 0.97 |
| no hour | 29 | 0 | 7.93 | **2.01** | 5.03 | 7.57 | 8 | 10.12 | 3.62 | 3.57 | 5.48 | 0.45 |
| ambiguous time of day | 53 | excluded | 15.46 | 7.70 | 0.99 | 7.79 | 10 | 5.22 | 3.67 | 2.58 | 0.86 | |

Every assigned branch agrees with the anchored check and keeps Mars above
the horizon. Most excluded readings would have been evening ones (Mars is up
for 94 percent of them at +12 hours and for 6 percent as stamped); 40 of the
53 are from 1592, whose unmarked hours 6 to 8 have no marked reading within
30 days, so the 1592 campaign keeps one epoch. The weakest kept branch is the
last unmarked one: the anchored residual favours the stamped morning, while
the raw residual of the July 1593 readings, which have no marked reading
within 30 days, leans towards +24 hours. The readings without an hour are left
at 00:00 of the written date; for the few marked as evening this is most of
a day early. Over the 870 kept readings the raw median is 2.33 arcmin, against
3.41 for all 923 readings as stamped.

The release before this correction read every hour as a morning hour and
every date as Julian, and had 354 epochs on 223 written dates.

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
(Spearman rho of -0.19 between residual and transit altitude) and 16 gross
errors above 60 arcmin, all in the training years. A six-parameter Keplerian
orbit fitted to the training years does slightly better than the unfitted
modern elements on the held-out years (1.24 against 2.59 arcmin); with
declination alone, the orbit scale and the phase are nearly interchangeable
(their fitted values correlate at 0.98). Before the morning and evening
assignment and the Gregorian correction of 1600, the fitted orbit trailed the
modern elements held out (13.31 against 3.48 arcmin); that gap was the 12
hour timestamp error. These facts are the reason the paper fixes a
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
