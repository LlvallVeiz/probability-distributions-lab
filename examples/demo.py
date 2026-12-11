"""Run the CLI demo from a checkout without installing the package.

    python3 examples/demo.py [--seed 42] [--samples 20000]

Equivalent to ``python3 -m probability_distributions_lab`` from the repo
root; ``examples/output.txt`` is a captured run of exactly this command
with the default arguments.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from probability_distributions_lab.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
