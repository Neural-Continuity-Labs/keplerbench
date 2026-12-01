"""Historical Mars sub-benchmark: Tycho Brahe's Mars declinations.

The observations are Tycho's, printed in Dreyer's edition of the Opera Omnia
(vols. X to XIII, Copenhagen 1923 to 1926) and public domain. The
machine-readable transcription used here is Wayne Pafko's spreadsheet
(https://www.pafko.com/tycho/observe.html, 2000), which carries a copyright
notice and no license. This module therefore does not ship the transcription.
It downloads the spreadsheet from the source site on the user's machine and
reproduces the reduction and the chronological split used by the pilot in the
paper, so that the epoch table is rebuilt locally rather than redistributed.

Reduction:

* rows with a finite day count (column 14, "days since 1 AD") and a finite
  declination (column 20, degrees) are kept;
* the stamped Julian day is column 14 plus 1721048.0, which is the written
  Julian-calendar date at Pafko's hour (column 12) and minute (column 13) read
  as a civil hour after MIDNIGHT (Pafko's decimal-date column applies the
  Gregorian shift twice and is not used);
* dates written from 1598 on are Gregorian and move 10 days earlier
  (calendar, below);
* each reading then gets a morning or evening assignment (see below), a shift
  of -12, 0, +12 or +24 hours added to the stamped Julian day, or is excluded
  when the text and the date structure cannot decide it;
* repeat readings at one (shifted) timestamp become their median, and
  timestamps whose readings spread by more than one degree are dropped;
* the split is chronological, training before Julian-calendar 1 January 1594
  and held out from then on.

Calendar (``gregorian_correction``). Denmark kept the Julian calendar until
1700. Tycho left Denmark in 1597 and observed in Bohemia from 1599, which had
used the Gregorian calendar since 1584, so the dates written there are
Gregorian. Pafko's day count converts every written date as Julian. The
release has no observations from 1597 to 1599, so in practice the rule moves
the 1600 readings 10 days earlier.

Morning and evening (``assign_time_shifts``). Tycho wrote most hours as
evening hours counted from noon, so "H.6 M.14" is usually 18:14, but Pafko's
day count reads every hour as a morning hour. The rule uses the Day and Time
strings (columns 2 and 3), Pafko's hour, the written date and the stamped
times of the other readings, and no ephemeris:

1. no hour (column 12 empty): kept as stamped (00:00 of the written date),
   since no hour is written to correct;
2. morning marker (MANE, A.M.): kept, except that an hour of 12 or more is
   counted from the previous noon and moves 12 hours earlier;
3. evening marker (VESPERI, AD VESPERAS, P.M.; not P.M.N.): +12 hours;
4. unmarked, hour 9 or more: +12 hours (no morning-marked reading has an hour
   from 8 to 11);
5. unmarked, hours 6 to 8, the hours at which Tycho observed both in the
   morning and in the evening: +12 hours if the same written date has an
   unmarked reading of hour 9 or more; otherwise decided by the marked
   readings at hours 5 to 8 within 30 days (all morning: kept; all evening:
   +12 hours); with none, or with both kinds, excluded;
6. unmarked, hour 5 or less, with an evening reading of rule 4 or 5 under the
   same written date at most 2 hours later on the clock (a session starting in
   twilight): +12 hours;
7. unmarked, hour 5 or less, with such an evening reading elsewhere under the
   same written date (the night is dated by its evening, noon to noon): +24
   hours;
8. unmarked, hour 5 or less, with an excluded reading of hours 6 to 8 under
   the same written date: excluded; otherwise kept (morning of the written
   date).

Excluded readings are counted in the sidecar as "ambiguous time of day".
The evidence for each branch is tabulated in docs/historical.md.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import csv
import hashlib
import re
import urllib.request

import numpy as np

PAFKO_URL = "https://www.pafko.com/tycho/mars.xls"
PAFKO_JD_OFFSET = 1721048.0
SPLIT_YEAR = 1594
DEFAULT_CACHE = Path.home() / ".cache" / "keplerbench"
FIELDS = ("epoch_index", "jd", "year", "declination_deg", "n_repeats", "split")


def julian_calendar_to_jd(year, month, day, hour=0.0, minute=0.0):
    """Julian day number of a Julian-calendar date (Meeus, chapter 7).

    Tycho's Denmark kept the Julian calendar, so no Gregorian correction applies.
    """

    y = np.asarray(year, dtype=float)
    m = np.asarray(month, dtype=float)
    d = np.asarray(day, dtype=float) + np.asarray(hour, dtype=float) / 24.0 + np.asarray(minute, dtype=float) / 1440.0
    y2 = np.where(m <= 2, y - 1, y)
    m2 = np.where(m <= 2, m + 12, m)
    return np.floor(365.25 * (y2 + 4716)) + np.floor(30.6001 * (m2 + 1)) + d - 1524.5


def julian_calendar_date(jd: float) -> tuple[int, int, int]:
    """Julian-calendar civil date (year, month, day) of a Julian day number (Meeus, chapter 7)."""

    z = int(jd + 0.5)
    b = z + 1524
    c = int((b - 122.1) / 365.25)
    d = int(365.25 * c)
    e = int((b - d) / 30.6001)
    month = e - 1 if e < 14 else e - 13
    return (c - 4716 if month > 2 else c - 4715), month, b - d - int(30.6001 * e)


def julian_calendar_year(jd: float) -> int:
    """Julian-calendar year of a Julian day number (Meeus, chapter 7, Julian branch)."""

    z = int(jd + 0.5)
    b = z + 1524
    c = int((b - 122.1) / 365.25)
    d = int(365.25 * c)
    e = int((b - d) / 30.6001)
    month = e - 1 if e < 14 else e - 13
    return c - 4716 if month > 2 else c - 4715


MORNING_MARKER = re.compile(r"\bMANE\b|A\.\s*M\.")
EVENING_MARKER = re.compile(r"VESPER|P\.\s*M\.(?!\s*N)")
CONTIGUOUS_HOURS = 2.0
EVENING_FROM_HOUR = 9.0          # no morning-marked reading has an hour from 8 to 11
OVERLAP_HOURS = (6.0, 8.0)       # unmarked hours that can be a morning or an evening
CONTEXT_HOURS = (5.0, 8.0)       # marked readings used as campaign context for the overlap
CONTEXT_DAYS = 30.0
GREGORIAN_FROM_YEAR = 1598       # Tycho left Denmark in 1597; Bohemia was Gregorian
GREGORIAN_OFFSET_DAYS = 10.0
AMBIGUOUS = "ambiguous time of day (excluded)"


def _marker(day_text, time_text):
    text = f"{day_text or ''} | {time_text or ''}".upper()
    if MORNING_MARKER.search(text):
        return "morning"
    if EVENING_MARKER.search(text):
        return "evening"
    return None


def assign_time_shifts(day_text, time_text, hour, date_key, jd_stamped) -> tuple[np.ndarray, list[str]]:
    """Per-reading shift in days (to add to the stamped Julian day) and the rule that set it.

    Uses only the Day and Time strings, Pafko's hour, the written date and the
    stamped time of the other readings; no ephemeris. Readings that these
    cannot decide get a NaN shift and the reason AMBIGUOUS, and are excluded
    from the epoch table. The rules are listed in the module docstring.
    """

    hour = np.asarray(hour, dtype=float)
    jd_stamped = np.asarray(jd_stamped, dtype=float)
    n = len(hour)
    marker = [_marker(day_text[i], time_text[i]) for i in range(n)]
    timed = np.isfinite(hour)
    unmarked = np.array([m is None for m in marker]) & timed
    by_date: dict[object, list[int]] = defaultdict(list)
    for i in range(n):
        by_date[date_key[i]].append(i)
    context = np.array([m is not None for m in marker]) & timed & (hour >= CONTEXT_HOURS[0]) & (hour <= CONTEXT_HOURS[1])
    is_morning = np.array([m == "morning" for m in marker])

    shifts = np.full(n, np.nan)
    reasons = [""] * n
    # rules 1 to 4: no hour, markers, unmarked from hour 9
    for i in range(n):
        if not timed[i]:
            shifts[i], reasons[i] = 0.0, "no hour"
        elif marker[i] == "morning":
            shifts[i], reasons[i] = ((-0.5, "morning marker, hour 12 or more") if hour[i] >= 12
                                     else (0.0, "morning marker"))
        elif marker[i] == "evening":
            shifts[i], reasons[i] = 0.5, "evening marker"
        elif hour[i] >= EVENING_FROM_HOUR:
            shifts[i], reasons[i] = 0.5, "unmarked, hour 9 or more"
    # rule 5: unmarked hours 6 to 8
    for i in np.where(unmarked & (hour >= OVERLAP_HOURS[0]) & (hour <= OVERLAP_HOURS[1]))[0]:
        if any(unmarked[j] and hour[j] >= EVENING_FROM_HOUR for j in by_date[date_key[i]]):
            shifts[i], reasons[i] = 0.5, "unmarked, hours 6 to 8, evening session of the same date"
            continue
        near = context & (np.abs(jd_stamped - jd_stamped[i]) <= CONTEXT_DAYS)
        n_morning, n_evening = int((near & is_morning).sum()), int((near & ~is_morning).sum())
        if n_morning and not n_evening:
            shifts[i], reasons[i] = 0.0, "unmarked, hours 6 to 8, campaign observed in the morning"
        elif n_evening and not n_morning:
            shifts[i], reasons[i] = 0.5, "unmarked, hours 6 to 8, campaign observed in the evening"
        else:
            reasons[i] = AMBIGUOUS
    # rules 6 to 8: unmarked hours 0 to 5, from the readings of hour 6 or more under the same date
    for i in np.where(unmarked & (hour <= 5))[0]:
        others = [j for j in by_date[date_key[i]] if unmarked[j] and hour[j] >= OVERLAP_HOURS[0]]
        evening = [hour[j] for j in others if shifts[j] == 0.5]
        if any(np.isnan(shifts[j]) for j in others):
            reasons[i] = AMBIGUOUS
        elif evening and min(h - hour[i] for h in evening) <= CONTIGUOUS_HOURS:
            shifts[i], reasons[i] = 0.5, "unmarked, hour 5 or less, contiguous with the evening"
        elif evening:
            shifts[i], reasons[i] = 1.0, "unmarked, hour 5 or less, after the evening of the same date"
        else:
            shifts[i], reasons[i] = 0.0, "unmarked, hour 5 or less, no evening that date"
    return shifts, reasons


def gregorian_correction(written_year) -> np.ndarray:
    """Days to add to the stamped Julian day for dates written in the Gregorian calendar.

    Every written date from GREGORIAN_FROM_YEAR on was recorded in Bohemia,
    which used the Gregorian calendar, and Pafko converted it as a Julian date.
    """

    year = np.asarray(written_year, dtype=float)
    return np.where(year >= GREGORIAN_FROM_YEAR, -GREGORIAN_OFFSET_DAYS, 0.0)


def fetch_pafko(cache_dir: Path = DEFAULT_CACHE, url: str = PAFKO_URL) -> Path:
    """Download Pafko's spreadsheet into the cache directory if it is not there yet."""

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / "tycho_mars_pafko.xls"
    if not target.exists():
        with urllib.request.urlopen(url, timeout=60) as response, target.open("wb") as handle:
            handle.write(response.read())
    return target


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reduce_pafko(xls_path: Path) -> list[dict[str, object]]:
    """Reduce the transcription to epochs, one per distinct timestamp, with the pilot's split."""

    return reduce_pafko_with_info(xls_path)[0]


def reduce_pafko_with_info(xls_path: Path) -> tuple[list[dict[str, object]], dict[str, int]]:
    """Reduce the transcription and report the reduction counts.

    Returns the epoch rows and a dictionary with the number of finite source
    rows, the number of timestamps dropped for an internal spread above one
    degree, and the number of epochs kept.
    """

    try:
        import pandas as pd
    except ImportError as error:  # pragma: no cover
        raise ImportError("the historical sub-benchmark needs pandas and xlrd: pip install 'keplerbench[historical]'") from error
    frame = pd.read_excel(xls_path, header=None)
    data = frame.iloc[6:].reset_index(drop=True)
    jd_raw = pd.to_numeric(data[14], errors="coerce").to_numpy(dtype=float) + PAFKO_JD_OFFSET
    dec_raw = pd.to_numeric(data[20], errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(jd_raw) & np.isfinite(dec_raw)
    jd_raw, dec_raw = jd_raw[ok], dec_raw[ok]
    sub = data[ok].reset_index(drop=True)
    text = lambda column: [value if isinstance(value, str) else "" for value in sub[column]]  # noqa: E731
    hour = pd.to_numeric(sub[12], errors="coerce").to_numpy(dtype=float)
    date_key = list(zip(sub[8], sub[9], sub[10]))
    shifts, reasons = assign_time_shifts(text(2), text(3), hour, date_key, jd_raw)
    written_year = pd.to_numeric(sub[8], errors="coerce").to_numpy(dtype=float)
    calendar = gregorian_correction(written_year)
    keep = np.isfinite(shifts)
    jd_raw = (jd_raw + shifts + calendar)[keep]
    dec_raw = dec_raw[keep]

    groups: dict[float, list[int]] = defaultdict(list)
    for index, key in enumerate(np.round(jd_raw, 5)):
        groups[float(key)].append(index)
    split_jd = float(julian_calendar_to_jd(SPLIT_YEAR, 1, 1))
    rows: list[dict[str, object]] = []
    dropped = 0
    for key in sorted(groups):
        values = dec_raw[np.array(groups[key])]
        if np.ptp(values) > 1.0:
            dropped += 1
            continue
        rows.append({
            "epoch_index": len(rows),
            "jd": key,
            "year": julian_calendar_year(key),
            "declination_deg": float(np.median(values)),
            "n_repeats": len(values),
            "split": "train" if key < split_jd else "heldout",
        })
    reason_counts = {reason: reasons.count(reason) for reason in sorted(set(reasons))}
    info = {"n_raw_rows": int(ok.sum()), "n_dropped_spread": dropped, "n_epochs": len(rows),
            "n_dates": len({julian_calendar_date(row["jd"]) for row in rows}),
            "n_nights": len({int(np.floor(row["jd"])) for row in rows}),
            "time_assignment": reason_counts,
            "n_ambiguous_time_of_day": int((~keep).sum()),
            "n_gregorian_dates": int((calendar != 0.0).sum())}
    return rows, info


def write_epochs(rows: list[dict[str, object]], output: Path) -> None:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_split(rows: list[dict[str, object]], output: Path) -> None:
    """Write the split without declinations: epoch index, Julian day, year, label."""

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("epoch_index", "jd", "year", "split"))
        writer.writeheader()
        writer.writerows({k: row[k] for k in ("epoch_index", "jd", "year", "split")} for row in rows)


def summary(rows: list[dict[str, object]]) -> dict[str, object]:
    n_train = sum(row["split"] == "train" for row in rows)
    return {"epochs": len(rows), "train": n_train, "heldout": len(rows) - n_train, "split_year": SPLIT_YEAR}
