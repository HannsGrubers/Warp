"""Prepare and verify a COLMAP dataset without starting a training job.

For interactive training use File > Import COLMAP solve in Warp. This command
is the same conversion and binary verification for a new standalone folder.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from studio_config import COLMAP, SOLVER

# The package's python312._pth already includes this search path. Source runs
# from the development interpreter need it for the common sparse-file writer.
sys.path.insert(0, str(SOLVER))

from verify_export import audit

from colmap_import.pipeline import Options, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Dataset folder, sparse component or COLMAP table")
    parser.add_argument("--images", type=Path, help="Photo root if images are stored separately")
    parser.add_argument("--out", type=Path, required=True, help="New directory to create")
    parser.add_argument("--views", type=int, help="Optional evenly spaced subset in IMAGE_ID order")
    parser.add_argument("--long-edge", type=int, default=1920)
    parser.add_argument("--max-points", type=int, default=600_000)
    parser.add_argument(
        "--rebuild", action="store_true", help="Match photos to generate a new seed at fixed poses"
    )
    parser.add_argument(
        "--colmap", type=Path, default=COLMAP, help="Feature tool for camera-only imports"
    )
    args = parser.parse_args()
    options = Options(args.views, args.long_edge, args.max_points, args.rebuild)

    def progress(current, total, message):
        if current == 0 or current == total or current % 50 == 0:
            print(message, flush=True)

    try:
        summary, _ = prepare(
            args.model,
            args.images,
            args.out,
            options,
            feature_tool=args.colmap,
            progress=progress,
        )
        audit(args.out)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"COLMAP import failed. {error}\n")
    print("Verified input", args.out / "input")
    if summary["untracked_points"]:
        print("Points without image tracks initialize geometry and color only.")


if __name__ == "__main__":
    main()
