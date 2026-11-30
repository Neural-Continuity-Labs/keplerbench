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
    assert len(rows) == 356
    assert sum(r["split"] == "train" for r in rows) == 268
    assert sum(r["split"] == "heldout" for r in rows) == 88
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


def test_morning_evening_assignment_rule():
    from keplerbench.historical.tycho import classify_reading

    # morning markers keep the stamped hour; an hour of 12 or more counts from the previous noon
    assert classify_reading("DIE 22 SEPTEMBRIS, MANE.", "H.4 M.21", 4, []) == (0.0, "morning marker")
    assert classify_reading("DIE 9 JANUARIJ.", "A.M.", 3, [])[0] == 0.0
    assert classify_reading("DIE 13 MAIJ, MANE.", "H.12 M.53 5/6", 12, [])[0] == -0.5
    # evening markers are hours after noon, whatever the hour
    assert classify_reading("DIE 15 NOUEMBRIS, VESPERI.", "H.10 M.15 3/4", 10, []) == (0.5, "evening marker")
    assert classify_reading("EODEM DIE 3 MARTIJ P.M.", "H.7 M.33 1/2", 7, [])[0] == 0.5
    assert classify_reading("Die 14 Januarij", "H. 16 M. 40 P.M.", 16, [])[0] == 0.5
    assert classify_reading("DIE 20 DECEMBRIS AD VESPERAS.", "H.8", 8, [])[0] == 0.5
    # P.M.N. is not an evening marker: the reading falls to the unmarked rules
    assert classify_reading("DIE 23 SEPTEMBRIS.", "H.5 M.12 P.M.N.", 5, []) == (0.0, "unmarked, hour 5 or less, alone")
    # unmarked: evening hours from 6 on
    assert classify_reading("DIE 10 NOUEMBRIS.", "H.6 M.36", 6, [6.0])[0] == 0.5
    assert classify_reading("DIE 24 MAIJ.", "H.13 M.2", 13, [13.0])[0] == 0.5
    # unmarked small hours: contiguous with the evening session, after it, or alone
    assert classify_reading("DIE 29 DECEMBRIS.", "H.5 M.10", 5, [6.0]) == (0.5, "unmarked, hour 5 or less, contiguous with the evening")
    assert classify_reading("DIE 29 JUNIJ.", "H.1 M.18", 1, [12.0]) == (1.0, "unmarked, hour 5 or less, after the evening of the same date")
    assert classify_reading("DIE 31 JULIJ.", "H.1 M.8 1/2", 1, []) == (0.0, "unmarked, hour 5 or less, alone")
    # no hour: nothing to correct
    assert classify_reading("DIE 18 JANUARIJ, VESPERI.", "", float("nan"), []) == (0.0, "no hour")


def test_assignment_uses_the_whole_date_and_the_visibility_veto():
    from keplerbench.historical.tycho import assign_time_shifts, julian_calendar_to_jd, mars_altitude_deg

    # 3 March 1587: morning readings before an evening marked P.M. stay in the morning;
    # 4 March 1587: unmarked evening readings, then small hours of the same night move a day on.
    day = ["DIE 3 MARTIJ.", "EODEM DIE 3 MARTIJ P.M.", "DIE 4 MARTIJ.", "DIE 4 MARTIJ."]
    time = ["H.1 M.30", "H.7 M.33", "H.7 M.22", "H.1 M.44"]
    hour = [1.0, 7.0, 7.0, 1.0]
    key = [(1587, 3, 3), (1587, 3, 3), (1587, 3, 4), (1587, 3, 4)]
    jd = [float(julian_calendar_to_jd(y, m, d, h)) for (y, m, d), h in zip(key, hour)]
    shifts, reasons = assign_time_shifts(day, time, hour, key, jd)
    assert shifts.tolist() == [0.0, 0.5, 0.5, 1.0]

    # 6 November 1588, H.6 M.44 unmarked: at 18:44 Mars is below the horizon of Hven,
    # at 06:44 it is up, so the veto keeps the morning hour.
    jd_stamped = float(julian_calendar_to_jd(1588, 11, 6, 6, 44))
    assert mars_altitude_deg(jd_stamped + 0.5) < 0 < mars_altitude_deg(jd_stamped)
    shifts, reasons = assign_time_shifts(["DIE 6 NOUEMBRIS."], ["H.6 M.44"], [6.0], [(1588, 11, 6)], [jd_stamped])
    assert shifts.tolist() == [0.0] and reasons == ["unmarked, kept by the visibility veto"]
