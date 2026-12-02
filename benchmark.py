"""Measure wall time and peak RSS for one segmentation mode on Linux."""

import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["pixel-rgb", "pixel-rgbxy", "superpixel"], required=True)
    parser.add_argument("--input", type=Path, default=Path("examples/images"))
    parser.add_argument("--output", type=Path, default=Path("outputs/benchmark"))
    parser.add_argument("--max-side", type=int, default=360)
    args = parser.parse_args()
    if not sys.platform.startswith("linux") or args.max_side < 1:
        parser.error("Run on Linux with a positive --max-side")
    source = Path(__file__).resolve().parent / "src" / "segment.py"
    environment = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    start = perf_counter()
    completed = subprocess.run(
        [sys.executable, str(source), "--input", str(args.input), "--output", str(args.output),
         "--mode", args.mode, "--clusters", "5", "--seed", "42", "--max-side", str(args.max_side)],
        stdout=sys.stderr, env=environment,
    )
    elapsed = perf_counter() - start
    if completed.returncode:
        return completed.returncode
    print(json.dumps({
        "mode": args.mode, "max_side": args.max_side, "clusters": 5, "seed": 42,
        "wall_seconds": round(elapsed, 3),
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024, 2),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
