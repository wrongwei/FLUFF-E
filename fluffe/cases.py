"""
cases.py -- test-case definition and spreadsheet I/O.

A spreadsheet (.xlsx or .csv) holds one case per row. Columns (header names
are matched case-insensitively; unit suffixes are optional):

    For each DoF in roll, pitch, yaw (deg, about lab x, y, z) and
    surge, sway, plunge (mm, along lab x, y, z; x downstream, z up):
        <dof>_mean_<unit>  static (mean) offset from the zero position (blank = 0)
        <dof>_amp_<unit>   amplitude                       (blank = 0, DoF unused)
        <dof>_freq_hz      frequency
        <dof>_phase_deg    phase offset                    (blank = 0)
        <dof>_wave         sine | triangle                 (blank = sine)
        <dof>_asym         amplitude fraction in (0, 1]    (blank = 1, symmetric)
    n_periods          measured periods N_p (of the lowest frequency used)
    n_startup          start-up periods N_s (same number for cool-down)
    flume_speed_cm_s   flow speed
    isDone             0/1, set to 1 when the case has been recorded
    error              0 ok, 1 motion not possible, 2 error during the run

The zero position (every mean offset 0) is: propulsor midway between the
test-section walls, abeam of the arm base, its top at the water surface,
unrotated. So plunge_mean_mm = -50 puts the top of the propulsor 50 mm under
water; it is the equilibrium immersion depth.

The case number is the row's position among the data rows (first data row =
case 1). Any other columns are kept untouched.

CaseSheet keeps the raw table so the GUI can show and edit it; `parse()`
turns rows into Case objects and reports what is wrong with the rest.
"""

from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from .waveforms import WAVEFORMS, normalise_wave_name

ROT_DOFS = ("roll", "pitch", "yaw")          # about lab x, y, z
TRANS_DOFS = ("surge", "sway", "plunge")     # along lab x, y, z
DOFS = ROT_DOFS + TRANS_DOFS            # column order used everywhere
# Names used by the first version of this program. "pitch" meant something
# else then (rotation about the span, now yaw), so an old spreadsheet must
# never be read silently.
_OLD_DOFS = ("flap", "row", "heave", "dive")
DOF_UNITS = {d: "deg" for d in ROT_DOFS} | {d: "mm" for d in TRANS_DOFS}

ERR_NONE, ERR_INFEASIBLE, ERR_RUNTIME = 0, 1, 2

# Canonical header for each internal key, in template order.
_DOF_COLUMNS = [
    ("mean", lambda d: f"{d}_mean_{DOF_UNITS[d]}"),
    ("amp", lambda d: f"{d}_amp_{DOF_UNITS[d]}"),
    ("freq", lambda d: f"{d}_freq_hz"),
    ("phase", lambda d: f"{d}_phase_deg"),
    ("wave", lambda d: f"{d}_wave"),
    ("asym", lambda d: f"{d}_asym"),
]
_GENERAL_COLUMNS = ["n_periods", "n_startup", "flume_speed_cm_s"]
FLAG_COLUMNS = ["isDone", "error"]

_ALIASES = {
    "amplitude": "amp", "frequency": "freq", "waveform": "wave",
    "offset": "mean", "static": "mean", "static_offset": "mean", "mean_offset": "mean",
    "asymmetry": "asym", "amp_fraction": "asym", "amplitude_fraction": "asym",
    "np": "n_periods", "n_p": "n_periods", "periods": "n_periods",
    "ns": "n_startup", "n_s": "n_startup", "startup_periods": "n_startup",
    "n_startup_cooldown": "n_startup",
    "flume_speed": "flume_speed_cm_s", "speed": "flume_speed_cm_s",
    "u": "flume_speed_cm_s",
    "is_done": "isdone", "done": "isdone", "error_flag": "error",
}
_UNIT_SUFFIX = re.compile(r"_(deg|mm|hz|cm_s|cm_per_s)$")


def canonical_headers() -> list[str]:
    """Column headers of a complete spreadsheet, in template order."""
    cols = [make(d) for d in DOFS for _, make in _DOF_COLUMNS]
    return cols + _GENERAL_COLUMNS + FLAG_COLUMNS


def header_key(header) -> str:
    """
    Reduce a header cell to its internal key: 'Pitch Amp (deg)' -> 'pitch_amp',
    'N_p' -> 'n_periods', 'isDone' -> 'isdone'. Unknown headers map to
    themselves (normalised) and are simply carried along.
    """
    h = re.sub(r"[^a-z0-9]+", "_", str(header or "").strip().lower()).strip("_")
    for canon in _GENERAL_COLUMNS:          # exact canonical names first
        if h == canon:
            return canon
    h = _UNIT_SUFFIX.sub("", h)
    if h in _ALIASES:
        return _ALIASES[h]
    for d in DOFS:
        if h.startswith(d + "_"):
            param = h[len(d) + 1:]
            return f"{d}_{_ALIASES.get(param, param)}"
    return h


# ----------------------------------------------------------------------
# Case
# ----------------------------------------------------------------------
@dataclass
class DofMotion:
    """Static offset and oscillation of one degree of freedom."""
    amp: float = 0.0      # deg or mm; 0 = this DoF does not oscillate
    freq: float = 0.0     # Hz
    phase: float = 0.0    # deg
    wave: str = "sine"
    asym: float = 1.0     # amplitude fraction, 1 = symmetric
    mean: float = 0.0     # deg or mm; static offset from the zero position

    @property
    def active(self) -> bool:
        return self.amp != 0.0


@dataclass
class Case:
    number: int                               # 1-based case number
    dofs: dict = field(default_factory=lambda: {d: DofMotion() for d in DOFS})
    n_periods: float = 0.0
    n_startup: float = 0.0
    flume_speed_cm_s: float = 0.0
    is_done: int = 0
    error: int = 0

    @property
    def means(self) -> list:
        """Static offsets [roll, pitch, yaw, surge, sway, plunge]."""
        return [self.dofs[d].mean for d in DOFS]

    @property
    def tilted(self) -> bool:
        """True if any rotation has a static offset (it is ramped in and out)."""
        return any(self.dofs[d].mean != 0.0 for d in ROT_DOFS)

    @property
    def ref_freq(self) -> float:
        """Lowest frequency among the moving DoFs (Hz); 0 if none is given."""
        freqs = [m.freq for m in self.dofs.values() if m.active and m.freq > 0]
        if not freqs:       # nothing moves: fall back to any frequency given
            freqs = [m.freq for m in self.dofs.values() if m.freq > 0]
        return min(freqs) if freqs else 0.0

    @property
    def period(self) -> float:
        return 1.0 / self.ref_freq

    @property
    def t_startup(self) -> float:
        return self.n_startup * self.period

    @property
    def t_measure(self) -> float:
        return self.n_periods * self.period

    @property
    def t_total(self) -> float:
        """Start-up + measurement + cool-down."""
        return 2.0 * self.t_startup + self.t_measure

    @property
    def single_frequency(self) -> bool:
        """True if every moving DoF repeats exactly once per reference period
        or an integer number of times (the pattern repeats each period)."""
        f0 = self.ref_freq
        for m in self.dofs.values():
            if m.active:
                ratio = m.freq / f0
                if abs(ratio - round(ratio)) > 1e-9:
                    return False
        return True

    def validate(self, min_startup: float = 1.0) -> list[str]:
        """Parameter problems that make the case impossible to run."""
        problems = []
        for name, m in self.dofs.items():
            if not m.active:
                continue
            if m.freq <= 0:
                problems.append(f"{name}: amplitude given but frequency is not > 0")
            if m.wave not in WAVEFORMS:
                problems.append(f"{name}: unknown waveform '{m.wave}' "
                                f"(use {', '.join(WAVEFORMS)})")
            if not 0.0 < m.asym <= 1.0:
                problems.append(f"{name}: asymmetry {m.asym:g} must be in (0, 1]")
        if self.ref_freq <= 0:
            problems.append("no frequency given")
        if self.n_periods <= 0:
            problems.append("n_periods must be > 0")
        moving = any(m.active for m in self.dofs.values()) or self.tilted
        if moving and self.n_startup < min_startup:
            problems.append(f"n_startup must be >= {min_startup:g} so the motion "
                            f"starts gently")
        if self.n_startup < 0:
            problems.append("n_startup must be >= 0")
        if self.flume_speed_cm_s < 0:
            problems.append("flume speed must be >= 0")
        return problems

    def describe(self) -> dict:
        """Flat, ordered description for file headers."""
        out = {}
        for name, m in self.dofs.items():
            unit = DOF_UNITS[name]
            out[f"{name}_mean_{unit}"] = m.mean
            out[f"{name}_amp_{unit}"] = m.amp
            out[f"{name}_freq_hz"] = m.freq
            out[f"{name}_phase_deg"] = m.phase
            out[f"{name}_wave"] = m.wave
            out[f"{name}_asym"] = m.asym
        out["n_periods"] = self.n_periods
        out["n_startup"] = self.n_startup
        out["flume_speed_cm_s"] = self.flume_speed_cm_s
        return out


class CaseError(ValueError):
    """A spreadsheet row that cannot be turned into a Case."""


def _number(value, name, default=0.0) -> float:
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        raise CaseError(f"{name}: '{value}' is not a number") from None


# ----------------------------------------------------------------------
# Spreadsheet
# ----------------------------------------------------------------------
def coerce_cell(text):
    """Text typed into the GUI table -> int, float, str or None."""
    if text is None:
        return None
    if not isinstance(text, str):
        return text
    s = text.strip()
    if not s:
        return None
    try:
        f = float(s)
    except ValueError:
        return s
    return int(f) if f.is_integer() and "." not in s and "e" not in s.lower() else f


class CaseSheet:
    """
    The spreadsheet as a table: `headers` (list of str) and `rows` (list of
    lists of cell values). Load, edit in place, parse into cases, save.
    """

    def __init__(self, headers=None, rows=None, path=None):
        self.path = Path(path) if path else None
        self.headers = list(headers) if headers else canonical_headers()
        self.rows = [list(r) for r in (rows or [])]
        self.has_formulas = False
        self._ensure_flag_columns()
        self._pad_rows()

    # ------------------------------------------------------------ loading
    @classmethod
    def load(cls, path) -> "CaseSheet":
        path = Path(path)
        suffix = path.suffix.lower()
        has_formulas = False
        if suffix in (".xlsx", ".xlsm"):
            import openpyxl
            wb = openpyxl.load_workbook(path, data_only=True)
            table = [list(r) for r in wb.active.iter_rows(values_only=True)]
            # A second pass without data_only reveals formulas, which a
            # values-only save would flatten.
            wf = openpyxl.load_workbook(path)
            has_formulas = any(c.data_type == "f"
                               for row in wf.active.iter_rows() for c in row)
        elif suffix in (".csv", ".txt"):
            with open(path, newline="", encoding="utf-8-sig") as f:
                table = [[coerce_cell(c) for c in row] for row in csv.reader(f)]
        else:
            raise ValueError(f"Unsupported spreadsheet type '{suffix}' "
                             f"(use .xlsx or .csv)")
        if not table:
            raise ValueError(f"{path.name} is empty")

        headers = ["" if h is None else str(h).strip() for h in table[0]]
        while headers and headers[-1] == "":        # trailing empty columns
            headers.pop()
        rows = []
        for r in table[1:]:
            r = (list(r) + [None] * len(headers))[:len(headers)]
            if any(c is not None and str(c).strip() != "" for c in r):
                rows.append(r)                      # skip fully blank rows
        sheet = cls(headers, rows, path)
        sheet.has_formulas = has_formulas
        return sheet

    # ------------------------------------------------------------ columns
    def _ensure_flag_columns(self):
        keys = [header_key(h) for h in self.headers]
        for name in FLAG_COLUMNS:
            if header_key(name) not in keys:
                self.headers.append(name)

    def _pad_rows(self):
        n = len(self.headers)
        for r in self.rows:
            r.extend([None] * (n - len(r)))

    def column(self, key: str):
        """Index of the column with internal key `key`, or None."""
        key = header_key(key)
        for i, h in enumerate(self.headers):
            if header_key(h) == key:
                return i
        return None

    def missing_columns(self) -> list[str]:
        """Required general columns that the sheet does not have."""
        return [c for c in _GENERAL_COLUMNS if self.column(c) is None]

    def old_columns(self) -> list[str]:
        """Headers that use the degree-of-freedom names of the first version."""
        return [h for h in self.headers
                if header_key(h).split("_")[0] in _OLD_DOFS
                and re.search(r"_(amp|freq|phase|wave|asym)$", header_key(h))]

    def has_depth_column(self) -> bool:
        """The first version's immersion-depth column, replaced by plunge_mean_mm."""
        return any(header_key(h) in ("depth", "immersion_depth") for h in self.headers)

    def problems(self) -> list[str]:
        """Reasons the sheet as a whole cannot be run."""
        out = []
        missing = self.missing_columns()
        if missing:
            out.append("no column for: " + ", ".join(missing))
        old = self.old_columns()
        if old:
            out.append(
                "it uses the old degree-of-freedom names (" + ", ".join(old[:3])
                + ("..." if len(old) > 3 else "") + "). The names are now roll, "
                "pitch, yaw (about x, y, z) and surge, sway, plunge (along x, y, "
                "z); the old 'pitch' is now 'yaw'. Rename the columns")
        if self.has_depth_column():
            out.append(
                "it has a depth_mm column. Immersion is now set by plunge_mean_mm: "
                "the height of the top of the propulsor above the water surface "
                "(negative = under water). Replace the column")
        return out

    # ------------------------------------------------------------ parsing
    def parse_row(self, index: int) -> Case:
        """Row `index` (0-based) -> Case. Raises CaseError with the reason."""
        row = self.rows[index]

        def cell(key):
            i = self.column(key)
            return None if i is None else row[i]

        case = Case(number=index + 1)
        for d in DOFS:
            case.dofs[d] = DofMotion(
                mean=_number(cell(f"{d}_mean"), f"{d} mean offset"),
                amp=_number(cell(f"{d}_amp"), f"{d} amplitude"),
                freq=_number(cell(f"{d}_freq"), f"{d} frequency"),
                phase=_number(cell(f"{d}_phase"), f"{d} phase"),
                wave=normalise_wave_name(cell(f"{d}_wave")),
                asym=_number(cell(f"{d}_asym"), f"{d} asymmetry", default=1.0),
            )
        case.n_periods = _number(cell("n_periods"), "n_periods")
        case.n_startup = _number(cell("n_startup"), "n_startup")
        case.flume_speed_cm_s = _number(cell("flume_speed_cm_s"), "flume speed")
        case.is_done = int(_number(cell("isdone"), "isDone"))
        case.error = int(_number(cell("error"), "error"))
        return case

    def parse(self):
        """
        All rows -> list of (Case or None, [problems]). A row with problems
        that prevent even building a Case yields (None, [reason]).
        """
        out = []
        for i in range(len(self.rows)):
            try:
                out.append((self.parse_row(i), []))
            except CaseError as e:
                out.append((None, [str(e)]))
        return out

    # ------------------------------------------------------------ editing
    def set_flag(self, index: int, name: str, value: int) -> None:
        self.rows[index][self.column(name)] = int(value)

    def get_flag(self, index: int, name: str) -> int:
        try:
            return int(_number(self.rows[index][self.column(name)], name))
        except CaseError:
            return 0

    def add_row(self, copy_from: int = None) -> int:
        """Append a row (a copy of `copy_from` with cleared flags, or blank)."""
        row = (list(self.rows[copy_from]) if copy_from is not None
               else [None] * len(self.headers))
        self.rows.append(row)
        idx = len(self.rows) - 1
        self.set_flag(idx, "isDone", 0)
        self.set_flag(idx, "error", 0)
        return idx

    def delete_row(self, index: int) -> None:
        del self.rows[index]

    # ------------------------------------------------------------ saving
    def save(self, path=None) -> Path:
        """
        Write the table (values only) to `path`, or back to where it was
        loaded from. Atomic: a temp file is written first, then swapped in.
        Raises PermissionError if the file is open in Excel.
        """
        path = Path(path) if path else self.path
        if path is None:
            raise ValueError("No file name to save to")
        suffix = path.suffix.lower()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp" + path.suffix)
        if suffix in (".xlsx", ".xlsm"):
            import openpyxl
            from openpyxl.styles import Font
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = "cases"
            ws.append(self.headers)
            for r in self.rows:
                ws.append(r)
            for c in ws[1]:
                c.font = Font(bold=True)
            ws.freeze_panes = "A2"
            for i, h in enumerate(self.headers, start=1):
                letter = openpyxl.utils.get_column_letter(i)
                ws.column_dimensions[letter].width = max(10, len(h) + 2)
            wb.save(tmp)
        elif suffix in (".csv", ".txt"):
            with open(tmp, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(self.headers)
                w.writerows([["" if c is None else c for c in r] for r in self.rows])
        else:
            raise ValueError(f"Unsupported spreadsheet type '{suffix}'")
        try:
            os.replace(tmp, path)
        except PermissionError:
            tmp.unlink(missing_ok=True)
            raise PermissionError(
                f"Cannot write {path.name}: is it open in another program?") from None
        return path

    def copy(self) -> "CaseSheet":
        s = CaseSheet(self.headers, self.rows, self.path)
        s.has_formulas = self.has_formulas
        return s


# ----------------------------------------------------------------------
# Template
# ----------------------------------------------------------------------
def write_template(path) -> Path:
    """Create an example spreadsheet with a few gentle cases."""
    sheet = CaseSheet()

    def row(**kw):
        r = [None] * len(sheet.headers)
        for key, value in kw.items():
            r[sheet.column(key)] = value
        sheet.rows.append(r)

    # Every static offset is 0: the zero position (propulsor centred, top at
    # the water surface, unrotated).
    common = dict(n_periods=10, n_startup=3, isDone=0, error=0,
                  **{f"{d}_mean": 0 for d in DOFS})
    # 1: pure yaw.  2: yaw + sway, 90 deg apart.  3: triangle sway.
    # 4: asymmetric roll.  5: two frequencies (periods counted at 0.5 Hz).
    row(yaw_amp=10, yaw_freq=0.5, yaw_wave="sine", yaw_asym=1,
        flume_speed_cm_s=20, **common)
    row(yaw_amp=15, yaw_freq=0.5, yaw_phase=90, yaw_wave="sine",
        sway_amp=30, sway_freq=0.5, sway_wave="sine",
        flume_speed_cm_s=20, **common)
    row(sway_amp=40, sway_freq=0.4, sway_wave="triangle",
        flume_speed_cm_s=20, **common)
    row(roll_amp=10, roll_freq=0.5, roll_wave="sine", roll_asym=0.5,
        flume_speed_cm_s=30, **common)
    row(yaw_amp=10, yaw_freq=1.0, surge_amp=20, surge_freq=0.5,
        flume_speed_cm_s=30, **common)
    return sheet.save(path)
