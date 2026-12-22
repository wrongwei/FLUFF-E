"""Case definition and spreadsheet round trips."""

import pytest

from fluffe.cases import (Case, CaseError, CaseSheet, DOFS, DofMotion,
                          canonical_headers, coerce_cell, header_key, write_template)
from conftest import make_sheet, quick_case


def test_degrees_of_freedom_are_the_lab_axes():
    assert DOFS == ("roll", "pitch", "yaw", "surge", "sway", "plunge")


def test_header_matching_is_forgiving():
    assert header_key("yaw_amp_deg") == "yaw_amp"
    assert header_key("Yaw Amp (deg)") == "yaw_amp"
    assert header_key("sway_amplitude_mm") == "sway_amp"
    assert header_key("ROLL_WAVEFORM") == "roll_wave"
    assert header_key("plunge_freq_hz") == "plunge_freq"
    assert header_key("plunge_mean_mm") == "plunge_mean"
    assert header_key("Pitch offset (deg)") == "pitch_mean"
    assert header_key("N_p") == "n_periods"
    assert header_key("flume_speed_cm_s") == "flume_speed_cm_s"
    assert header_key("Flume speed (cm/s)") == "flume_speed_cm_s"
    assert header_key("isDone") == "isdone"
    assert header_key("notes") == "notes"


def test_template_has_every_column(tmp_path):
    sheet = CaseSheet.load(write_template(tmp_path / "t.xlsx"))
    assert sheet.headers == canonical_headers()
    # Per DoF: mean, amp, freq, phase, wave, asym. Then 3 general + 2 flags.
    assert len(sheet.headers) == 6 * 6 + 3 + 2
    assert sheet.headers[:2] == ["roll_mean_deg", "roll_amp_deg"]
    assert "plunge_mean_mm" in sheet.headers and "depth_mm" not in sheet.headers
    assert sheet.problems() == []
    for case, problems in sheet.parse():
        assert problems == [] and case.validate() == []


def test_new_spreadsheet_defaults_to_the_zero_position(tmp_path):
    """Every static offset in a new sheet is 0: centred, top at the surface, unrotated."""
    sheet = CaseSheet.load(write_template(tmp_path / "t.xlsx"))
    for dof in DOFS:
        col = sheet.column(f"{dof}_mean")
        assert all(row[col] == 0 for row in sheet.rows)
    assert all(case.means == [0] * 6 for case, _ in sheet.parse())
    blank = CaseSheet(rows=[])
    blank.add_row()
    assert blank.parse_row(0).means == [0.0] * 6


@pytest.mark.parametrize("ext", ["xlsx", "csv"])
def test_round_trip(tmp_path, ext):
    path = make_sheet(tmp_path / f"s.{ext}", [
        quick_case(yaw_phase=45, yaw_wave="triangle", yaw_asym=0.5, yaw_mean=4),
        quick_case(sway_amp=20, sway_freq=1.0, sway_mean=-15)])
    sheet = CaseSheet.load(path)
    c1, c2 = (c for c, _ in sheet.parse())
    assert (c1.number, c2.number) == (1, 2)
    m = c1.dofs["yaw"]
    assert (m.mean, m.amp, m.freq, m.phase, m.wave, m.asym) == (4, 3, 2, 45, "triangle", 0.5)
    assert c1.dofs["sway"] == DofMotion()            # blank cells -> defaults
    assert c1.means == [0, 0, 4, 0, 0, -50] and c1.flume_speed_cm_s == 20
    assert c2.dofs["sway"].mean == -15
    assert (c1.is_done, c1.error) == (0, 0)

    sheet.set_flag(0, "isDone", 1)
    sheet.set_flag(1, "error", 2)
    sheet.save()
    again = CaseSheet.load(path)
    assert again.get_flag(0, "isDone") == 1 and again.get_flag(1, "error") == 2
    assert again.rows[0][again.column("yaw_wave")] == "triangle"


def test_reference_frequency_is_the_lowest_in_use():
    case = Case(1, n_periods=10, n_startup=2)
    case.dofs["yaw"] = DofMotion(amp=10, freq=2.0)
    case.dofs["sway"] = DofMotion(amp=20, freq=0.5)
    case.dofs["plunge"] = DofMotion(amp=0, freq=0.1)  # not moving: ignored
    assert case.ref_freq == 0.5
    assert case.period == 2.0
    assert case.t_measure == 20.0 and case.t_startup == 4.0 and case.t_total == 28.0
    assert case.single_frequency                     # 2.0 is a multiple of 0.5
    case.dofs["surge"] = DofMotion(amp=5, freq=0.7)
    assert not case.single_frequency


def test_validation_catches_bad_parameters():
    case = Case(1, n_periods=0, n_startup=0, flume_speed_cm_s=-1)
    case.dofs["yaw"] = DofMotion(amp=10, freq=0, wave="square", asym=1.5)
    text = " | ".join(case.validate())
    for expected in ("frequency is not > 0", "unknown waveform", "asymmetry",
                     "n_periods", "n_startup", "flume speed"):
        assert expected in text


def test_static_case_needs_a_frequency_and_a_ramp():
    """No oscillation: the frequency just sets the length of a 'period'."""
    case = Case(1, n_periods=5, n_startup=0)
    case.dofs["plunge"] = DofMotion(mean=-80)
    assert "no frequency given" in " | ".join(case.validate())
    case.dofs["yaw"] = DofMotion(freq=0.5)           # frequency only, no amplitude
    assert case.validate() == [] and case.period == 2.0
    # A mean rotation must be ramped in, so it needs start-up periods.
    case.dofs["yaw"] = DofMotion(freq=0.5, mean=10)
    assert case.tilted and "n_startup" in " | ".join(case.validate())
    case.n_startup = 2
    assert case.validate() == []


def test_unparseable_row_is_reported_not_raised(tmp_path):
    path = make_sheet(tmp_path / "s.xlsx", [quick_case(yaw_amp="lots")])
    sheet = CaseSheet.load(path)
    (case, problems), = sheet.parse()
    assert case is None and "not a number" in problems[0]
    with pytest.raises(CaseError):
        sheet.parse_row(0)


def test_extra_columns_and_blank_rows(tmp_path):
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["notes", "Yaw Amp (deg)", "yaw_freq_hz", "n_periods", "n_startup",
               "plunge_mean_mm", "flume_speed_cm_s"])
    ws.append(["first", 5, 1, 4, 2, -100, 10])
    ws.append([None] * 7)                             # blank row: dropped
    ws.append(["second", 6, 1, 4, 2, -100, 10])
    wb.save(tmp_path / "s.xlsx")
    sheet = CaseSheet.load(tmp_path / "s.xlsx")
    assert len(sheet.rows) == 2
    assert header_key(sheet.headers[-2]) == "isdone"  # flag columns were added
    assert sheet.parse_row(1).dofs["yaw"].amp == 6
    assert sheet.parse_row(1).dofs["plunge"].mean == -100
    sheet.save()
    assert CaseSheet.load(tmp_path / "s.xlsx").rows[1][0] == "second"   # kept


def test_formulas_are_detected(tmp_path):
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["yaw_amp_deg", "yaw_freq_hz"])
    ws.append([5, "=1/2"])
    wb.save(tmp_path / "f.xlsx")
    assert CaseSheet.load(tmp_path / "f.xlsx").has_formulas


def test_missing_required_columns():
    sheet = CaseSheet(headers=["yaw_amp_deg", "yaw_freq_hz"], rows=[[1, 1]])
    assert set(sheet.missing_columns()) == {"n_periods", "n_startup", "flume_speed_cm_s"}
    assert "no column for" in sheet.problems()[0]


def test_first_version_spreadsheets_are_refused():
    """'pitch' used to mean rotation about the span (now yaw): never read silently."""
    old = CaseSheet(headers=["pitch_amp_deg", "pitch_freq_hz", "flap_amp_deg",
                             "heave_amp_mm", "dive_freq_hz", "n_periods", "n_startup",
                             "depth_mm", "flume_speed_cm_s", "row"], rows=[[1] * 10])
    assert old.old_columns() == ["flap_amp_deg", "heave_amp_mm", "dive_freq_hz"]
    assert old.has_depth_column()
    text = " | ".join(old.problems())
    assert "old degree-of-freedom names" in text and "plunge_mean_mm" in text
    # A column merely called "row" is not mistaken for the old DoF.
    assert CaseSheet(headers=canonical_headers() + ["row"]).problems() == []


def test_edit_helpers():
    assert coerce_cell("  ") is None
    assert coerce_cell("3") == 3 and isinstance(coerce_cell("3"), int)
    assert coerce_cell("0.5") == 0.5
    assert coerce_cell("sine") == "sine"
    sheet = CaseSheet(rows=[])
    i = sheet.add_row()
    sheet.rows[i][sheet.column("yaw_amp")] = 4
    sheet.set_flag(i, "isDone", 1)
    j = sheet.add_row(copy_from=i)
    assert sheet.rows[j][sheet.column("yaw_amp")] == 4
    assert sheet.get_flag(j, "isDone") == 0           # copies start not-done
    sheet.delete_row(i)
    assert len(sheet.rows) == 1


def test_describe_lists_every_dof():
    d = Case(1).describe()
    assert all(f"{dof}_freq_hz" in d for dof in DOFS)
    assert "plunge_mean_mm" in d and "yaw_mean_deg" in d
