"""Start the FLUFF-E GUI:  python run_gui.py  [--sim]"""

import sys

from fluffe.gui.app import main

if __name__ == "__main__":      # required: the runner is a spawned child process
    sys.exit(main())
