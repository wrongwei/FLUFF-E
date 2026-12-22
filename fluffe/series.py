"""
series.py -- the output folder of one series and its bookkeeping.

A series is one spreadsheet. Its data go to  <output dir>/<series name>/ ,
where the series name is the spreadsheet's file name without extension. The
folder also holds a copy of the spreadsheet whose isDone / error flags are
updated as the series runs.

An optional file-name addendum is inserted after the series name
(<series>_<addendum>_0001_...). Files with a different addendum, or none,
are treated as someone else's: never counted as recorded, never deleted.

If the folder already exists the user chooses how to proceed:
    overwrite   delete this series' old data files and run every case
    append      keep the data and run only the cases that are missing
    (cancel)
"""

from __future__ import annotations

import re
from pathlib import Path

from .cases import CaseSheet, ERR_NONE

MODES = ("new", "overwrite", "append")


def clean_addendum(text) -> str:
    """Reduce a file-name addendum to letters, digits, '-' and '_'."""
    return re.sub(r"[^A-Za-z0-9_-]+", "-", str(text or "").strip()).strip("-_")


class SeriesFolder:
    def __init__(self, output_dir, spreadsheet, addendum: str = ""):
        self.spreadsheet = Path(spreadsheet)
        self.name = self.spreadsheet.stem
        self.addendum = clean_addendum(addendum)
        # Start of every data-file name of this series.
        self.prefix = self.name + (f"_{self.addendum}" if self.addendum else "")
        self.path = Path(output_dir) / self.name
        self.sheet_copy = self.path / self.spreadsheet.name
        # <prefix>_<0001>[in]_<YYMMDD-HHmm>.<txt|mat>
        self._pattern = re.compile(
            rf"^{re.escape(self.prefix)}_(\d{{4}})(in)?_\d{{6}}-\d{{4}}\.(txt|mat)$")

    def exists(self) -> bool:
        return self.path.is_dir()

    def data_files(self) -> list:
        """[(path, case number, is_inertial), ...] for this series' data files."""
        out = []
        if self.exists():
            for p in sorted(self.path.iterdir()):
                m = self._pattern.match(p.name)
                if m:
                    out.append((p, int(m.group(1)), bool(m.group(2))))
        return out

    def recorded(self, inertial: bool) -> set:
        """Case numbers that already have a .txt data file of the given kind."""
        return {n for p, n, is_in in self.data_files()
                if is_in == inertial and p.suffix == ".txt"}

    def prepare(self, mode: str) -> None:
        """Create the folder; in overwrite mode remove this series' old data."""
        if mode not in MODES:
            raise ValueError(f"unknown mode '{mode}'")
        if mode == "overwrite":
            for p, _, _ in self.data_files():   # only files this series wrote
                p.unlink()
        self.path.mkdir(parents=True, exist_ok=True)

    def data_path(self, stem: str, ext: str) -> Path:
        return self.path / f"{stem}.{ext}"


class SeriesBook:
    """
    The spreadsheet(s) being kept up to date during a series: the copy in the
    series folder (always) and the original (when possible -- not if it holds
    formulas, which a values-only save would flatten, or is open in Excel).
    """

    def __init__(self, sheet: CaseSheet, folder: SeriesFolder, log=None):
        self.sheet = sheet
        self.folder = folder
        self.log = log or (lambda level, msg: None)
        self._update_original = not sheet.has_formulas
        if sheet.has_formulas:
            self.log("warning", "The spreadsheet contains formulas, so its flags "
                     "are updated only in the copy in the series folder.")

    def plan(self, mode: str, include_inertial: bool) -> list:
        """
        Decide which rows to run and reset their flags. Returns the 0-based
        row indices to run, in order.

        A row is skipped if it is flagged isDone = 1 or (append mode) its
        data files already exist. Overwrite mode clears every flag first.
        """
        n = len(self.sheet.rows)
        if mode == "overwrite":
            for i in range(n):
                self.sheet.set_flag(i, "isDone", 0)
        have = self.folder.recorded(False) if mode == "append" else set()
        have_in = self.folder.recorded(True) if mode == "append" else set()
        to_run = []
        for i in range(n):
            number = i + 1
            on_disk = number in have and (not include_inertial or number in have_in)
            if on_disk:
                self.sheet.set_flag(i, "isDone", 1)
            if self.sheet.get_flag(i, "isDone") == 1:
                continue
            self.sheet.set_flag(i, "isDone", 0)     # blank cells become explicit 0
            self.sheet.set_flag(i, "error", ERR_NONE)
            to_run.append(i)
        self.save()
        return to_run

    def set_flags(self, index: int, is_done: int = None, error: int = None) -> None:
        if is_done is not None:
            self.sheet.set_flag(index, "isDone", is_done)
        if error is not None:
            self.sheet.set_flag(index, "error", error)
        self.save()

    def save(self) -> None:
        self.sheet.save(self.folder.sheet_copy)
        if self._update_original:
            try:
                self.sheet.save(self.sheet.path)
            except OSError as e:
                self._update_original = False       # warn once, then stop trying
                self.log("warning", f"Could not update flags in the original "
                         f"spreadsheet ({e}); the copy in the series folder is "
                         f"still being updated.")
