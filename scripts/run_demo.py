from __future__ import annotations

import sys

from size_estimator.main import main

if __name__ == "__main__":
    raise SystemExit(main(["--mode", "mock", *sys.argv[1:]]))
