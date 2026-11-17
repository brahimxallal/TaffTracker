"""Run the maintained offline playback benchmark."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tools.benchmarks.benchmark_pipeline import main

    main()
