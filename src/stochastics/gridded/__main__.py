"""Run the ``stochastics gridded`` command line as ``python -m stochastics.gridded``, an alias of that command."""

from __future__ import annotations

import sys

from stochastics.cli.gridded import main

if __name__ == "__main__":
    sys.exit(main())
