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
* each reading then gets a morning or evening assignment (see below), a shift
  of -12, 0, +12 or +24 hours added to the stamped Julian day;
* repeat readings at one (shifted) timestamp become their median, and
  timestamps whose readings spread by more than one degree are dropped;
* the split is chronological, training before Julian-calendar 1 January 1594
  and held out from then on.

Morning and evening (``assign_time_shifts``). Tycho wrote most hours as
evening hours counted from noon, so "H.6 M.14" is usually 18:14, but Pafko's
day count reads every hour as a morning hour. The rule, applied per reading
from the Day and Time strings (columns 2 and 3) and Pafko's hour:

1. no hour (column 12 empty): kept as stamped (00:00 of the written date),
   since no hour is written to correct;
2. morning marker (MANE, A.M.): kept, except that an hour of 12 or more is
   counted from the previous noon and moves 12 hours earlier;
3. evening marker (VESPERI, AD VESPERAS, P.M.; not P.M.N.): +12 hours;
4. unmarked, hour 6 or more: +12 hours;
5. unmarked, hour 5 or less, with an unmarked reading of hour 6 or more under
   the same written date at most 2 hours later on the clock (the session runs
   on from the evening twilight): +12 hours;
6. unmarked, hour 5 or less, with an unmarked reading of hour 6 or more
   anywhere else under the same written date (the night is dated by its
   evening, noon to noon): +24 hours;
7. unmarked, hour 5 or less, otherwise: kept (morning of the written date);
8. visibility veto, unmarked readings only: when the assignment puts Mars
   below the horizon of Hven and the stamped time does not, the stamped time
   is kept. This uses a low-precision mean-element ephemeris and decides the
   horizon only, a degree-level question; it changes 23 morning readings at
   hours 6 to 8 in autumn and winter, when Mars rises before the Sun.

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


HVEN_LAT_DEG = 55.9070
MORNING_MARKER = re.compile(r"\bMANE\b|A\.\s*M\.")
EVENING_MARKER = re.compile(r"VESPER|P\.\s*M\.(?!\s*N)")
CONTIGUOUS_HOURS = 2.0


def classify_reading(day_text: str, time_text: str, hour: float, evening_hours_same_date) -> tuple[float, str]:
    """Shift in days and the rule that sets it, from the text alone (rules 1 to 7 of the module docstring).

    `evening_hours_same_date` lists Pafko's hours of the unmarked readings of hour 6 or more
    under the same written date.
    """

    text = f"{day_text or ''} | {time_text or ''}".upper()
    if hour is None or not np.isfinite(hour):
        return 0.0, "no hour"
    if MORNING_MARKER.search(text):
        return (-0.5, "morning marker, hour 12 or more") if hour >= 12 else (0.0, "morning marker")
    if EVENING_MARKER.search(text):
        return 0.5, "evening marker"
    if hour >= 6:
        return 0.5, "unmarked, hour 6 or more"
    later = [h - hour for h in evening_hours_same_date]
    if later and min(later) <= CONTIGUOUS_HOURS:
        return 0.5, "unmarked, hour 5 or less, contiguous with the evening"
    if later:
        return 1.0, "unmarked, hour 5 or less, after the evening of the same date"
    return 0.0, "unmarked, hour 5 or less, alone"


def mars_altitude_deg(jd_local):
    """Approximate altitude of Mars at Hven (degrees) at a local solar time given as a Julian day.

    Low precision (about a degree): JPL mean elements of Mars and the Earth-Moon barycentre
    with their secular rates, precession as a shift in ecliptic longitude, and the hour angle
    taken from local apparent solar time. It only answers whether Mars was above the horizon.
    """

    jd = np.asarray(jd_local, dtype=float)
    T = (jd - 2451545.0) / 36525.0
    deg = np.pi / 180.0

    def helio(a, e, inc, L, varpi, node):
        M = np.mod((L - varpi) * deg + np.pi, 2 * np.pi) - np.pi
        E = M.copy()
        for _ in range(8):
            E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
        x, y = a * (np.cos(E) - e), a * np.sqrt(1 - e * e) * np.sin(E)
        w, O, i = (varpi - node) * deg, node * deg, inc * deg
        x1, y1 = np.cos(w) * x - np.sin(w) * y, np.sin(w) * x + np.cos(w) * y
        return np.stack([np.cos(O) * x1 - np.sin(O) * np.cos(i) * y1,
                         np.sin(O) * x1 + np.cos(O) * np.cos(i) * y1,
                         np.sin(i) * y1])

    mars = helio(1.52371034 + 0.00001847 * T, 0.09339410 + 0.00007882 * T, 1.84969142 - 0.00813131 * T,
                 -4.55343205 + 19140.30268499 * T, -23.94362959 + 0.44441088 * T, 49.55953891 - 0.29257343 * T)
    earth = helio(1.00000261 + 0.00000562 * T, 0.01671123 - 0.00004392 * T, -0.00001531 - 0.01294668 * T,
                  100.46457166 + 35999.37244981 * T, 102.93768193 + 0.32327364 * T, 0.0 * T)
    precession = 1.396971 * T * deg
    eps = (23.439291 - 0.0130042 * T) * deg

    def ra_dec(v):
        lon = np.arctan2(v[1], v[0]) + precession
        lat = np.arctan2(v[2], np.hypot(v[0], v[1]))
        ra = np.arctan2(np.sin(lon) * np.cos(eps) - np.tan(lat) * np.sin(eps), np.cos(lon))
        dec = np.arcsin(np.sin(lat) * np.cos(eps) + np.cos(lat) * np.sin(eps) * np.sin(lon))
        return ra, dec

    ra_sun, _ = ra_dec(-earth)
    ra_mars, dec_mars = ra_dec(mars - earth)
    local_hour = np.mod(jd + 0.5, 1.0) * 24.0
    hour_angle = (local_hour - 12.0) * 15.0 * deg + ra_sun - ra_mars
    phi = HVEN_LAT_DEG * deg
    return np.degrees(np.arcsin(np.sin(phi) * np.sin(dec_mars) + np.cos(phi) * np.cos(dec_mars) * np.cos(hour_angle)))


def assign_time_shifts(day_text, time_text, hour, date_key, jd_stamped) -> tuple[np.ndarray, list[str]]:
    """Per-reading shift in days (to add to the stamped Julian day) and the rule that set it.

    Rules 1 to 7 come from `classify_reading`; rule 8, the visibility veto, keeps the stamped
    time of an unmarked reading when the shifted time puts Mars below the horizon of Hven and
    the stamped time does not.
    """

    hour = np.asarray(hour, dtype=float)
    jd_stamped = np.asarray(jd_stamped, dtype=float)
    n = len(hour)
    evening_hours: dict[object, list[float]] = defaultdict(list)
    for i in range(n):
        text = f"{day_text[i] or ''} | {time_text[i] or ''}".upper()
        if np.isfinite(hour[i]) and hour[i] >= 6 and not MORNING_MARKER.search(text) and not EVENING_MARKER.search(text):
            evening_hours[date_key[i]].append(float(hour[i]))
    shifts = np.zeros(n)
    reasons: list[str] = []
    for i in range(n):
        shift, reason = classify_reading(day_text[i], time_text[i], hour[i], evening_hours.get(date_key[i], []))
        shifts[i] = shift
        reasons.append(reason)
    unmarked = np.array([r.startswith("unmarked") for r in reasons])
    moved = unmarked & (shifts != 0.0)
    if moved.any():
        alt_new = mars_altitude_deg(jd_stamped + shifts)
        alt_old = mars_altitude_deg(jd_stamped)
        veto = moved & (alt_new <= 0.0) & (alt_old > 0.0)
        for i in np.where(veto)[0]:
            shifts[i] = 0.0
            reasons[i] = "unmarked, kept by the visibility veto"
    return shifts, reasons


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
    jd_raw = jd_raw + shifts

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
            "time_assignment": reason_counts}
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
