"""
app.py -- start the GUI.

    python run_gui.py            normal use
    python run_gui.py --sim      start with "Simulate hardware" ticked
    python run_gui.py --inline   run the series in a thread of the GUI
                                 process (debugging only; timing is worse)
"""

from __future__ import annotations

import argparse
import sys


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="FLUFF-E experiment GUI")
    parser.add_argument("--sim", action="store_true",
                        help="start with simulated hardware selected")
    parser.add_argument("--inline", action="store_true",
                        help="run the series inside the GUI process (debugging)")
    parser.add_argument("--config-dir", default=None,
                        help="folder holding rig.json etc. (default: ./config)")
    args = parser.parse_args(argv)

    from PySide6.QtWidgets import QApplication
    from .main_window import MainWindow

    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    window = MainWindow(config_dir=args.config_dir, inline_runner=args.inline)
    if args.sim:
        window.sim_box.setChecked(True)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
