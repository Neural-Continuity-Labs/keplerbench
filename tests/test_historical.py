import csv
from pathlib import Path

import pytest

from keplerbench.historical.tycho import SPLIT_YEAR, julian_calendar_to_jd, julian_calendar_year, summary, write_epochs, write_split


def test_julian_calendar_round_trip():
    jd = float(julian_calendar_to_jd(1594, 1, 1))
    assert jd == 2303266.5
    assert julian_calendar_year(jd) == 1594
    assert julian_calendar_year(jd - 1.0) == 1593


def test_split_file_carries_no_declinations(tmp_path: Path):
    rows = [
        {"epoch_index": 0, "jd": 2299198.5, "year": 1582, "declination_deg": 23.1, "n_repeats": 1, "split": "train"},
        {"epoch_index": 1, "jd": 2303300.5, "year": 1594, "declination_deg": -5.0, "n_repeats": 2, "split": "heldout"},
    ]
    write_epochs(rows, tmp_path / "epochs.csv")
    write_split(rows, tmp_path / "split.csv")
    split = list(csv.DictReader((tmp_path / "split.csv").open()))
    assert [r["split"] for r in split] == ["train", "heldout"]
    assert "declination_deg" not in split[0]
    assert summary(rows) == {"epochs": 2, "train": 1, "heldout": 1, "split_year": SPLIT_YEAR}


def test_committed_split_matches_pilot_counts():
    path = Path(__file__).resolve().parents[1] / "data" / "historical" / "mars_split.csv"
    rows = list(csv.DictReader(path.open()))
    assert len(rows) == 340
    assert sum(r["split"] == "train" for r in rows) == 254
    assert sum(r["split"] == "heldout" for r in rows) == 86
    assert all(float(r["jd"]) < 2303266.5 for r in rows if r["split"] == "train")


def test_reduction_reproduces_split_when_source_available():
    xls = Path.home() / ".cache" / "keplerbench" / "tycho_mars_pafko.xls"
    if not xls.exists():
        pytest.skip("Pafko spreadsheet not fetched; run `keplerbench fetch-historical`")
    pytest.importorskip("pandas")
    from keplerbench.historical import reduce_pafko
    rows = reduce_pafko(xls)
    path = Path(__file__).resolve().parents[1] / "data" / "historical" / "mars_split.csv"
    committed = list(csv.DictReader(path.open()))
    assert [(r["jd"], r["split"]) for r in committed] == [(f"{row['jd']}", row["split"]) for row in rows]


def _assign(rows):
    from keplerbench.historical.tycho import assign_time_shifts, julian_calendar_to_jd

    day, time, hour, key = zip(*rows)
    jd = [float(julian_calendar_to_jd(y, m, d, h if h == h else 0.0)) for (y, m, d), h in zip(key, hour)]
    shifts, reasons = assign_time_shifts(list(day), list(time), list(hour), list(key), jd)
    return [None if s != s else float(s) for s in shifts], reasons


def test_marked_readings():
    shifts, _ = _assign([
        ("DIE 22 SEPTEMBRIS, MANE.", "H.4 M.21", 4.0, (1595, 9, 22)),
        ("DIE 13 MAIJ, MANE.", "H.12 M.53 5/6", 12.0, (1591, 5, 13)),
        ("DIE 15 NOUEMBRIS, VESPERI.", "H.10 M.15 3/4", 10.0, (1595, 11, 15)),
        ("Die 14 Januarij", "H. 16 M. 40 P.M.", 16.0, (1585, 1, 14)),
        ("DIE 18 JANUARIJ, VESPERI.", "", float("nan"), (1583, 1, 18)),
    ])
    assert shifts == [0.0, -0.5, 0.5, 0.5, 0.0]


def test_unmarked_readings_by_date_structure():
    # 4 March 1587: an evening session reaching hour 11, then small hours of the same night
    shifts, reasons = _assign([
        ("DIE 4 MARTIJ.", "H.7 M.22", 7.0, (1587, 3, 4)),
        ("DIE 4 MARTIJ.", "H.11 M.9", 11.0, (1587, 3, 4)),
        ("DIE 4 MARTIJ.", "H.1 M.44", 1.0, (1587, 3, 4)),
        ("DIE 29 DECEMBRIS.", "H.5 M.10", 5.0, (1593, 12, 29)),
        ("DIE 29 DECEMBRIS.", "H.6 M.1", 6.0, (1593, 12, 29)),
        ("DIE 29 DECEMBRIS.", "H.10 M.1", 10.0, (1593, 12, 29)),
        ("DIE 31 JULIJ.", "H.1 M.8 1/2", 1.0, (1593, 7, 31)),
    ])
    assert shifts == [0.5, 0.5, 1.0, 0.5, 0.5, 0.5, 0.0]
    assert reasons[3] == "unmarked, hour 5 or less, contiguous with the evening"


def test_unmarked_overlap_hours_need_campaign_context_or_are_excluded():
    from keplerbench.historical.tycho import AMBIGUOUS

    # hour 6 with only morning-marked readings at hours 5 to 8 nearby: a morning
    shifts, _ = _assign([
        ("DIE 6 NOUEMBRIS.", "H.6 M.44", 6.0, (1588, 11, 6)),
        ("DIE 8 NOUEMBRIS, MANE.", "H.6 M.10", 6.0, (1588, 11, 8)),
    ])
    assert shifts == [0.0, 0.0]
    # mixed context: excluded, and so is a small hour under the same date
    shifts, reasons = _assign([
        ("DIE 6 NOUEMBRIS.", "H.6 M.44", 6.0, (1588, 11, 6)),
        ("DIE 6 NOUEMBRIS.", "H.2 M.10", 2.0, (1588, 11, 6)),
        ("DIE 8 NOUEMBRIS, MANE.", "H.6 M.10", 6.0, (1588, 11, 8)),
        ("DIE 9 NOUEMBRIS, VESPERI.", "H.7 M.10", 7.0, (1588, 11, 9)),
    ])
    assert shifts[:2] == [None, None] and reasons[:2] == [AMBIGUOUS, AMBIGUOUS]


def test_dates_from_1598_are_gregorian():
    from keplerbench.historical.tycho import gregorian_correction

    assert gregorian_correction([1593, 1597, 1600]).tolist() == [0.0, 0.0, -10.0]
