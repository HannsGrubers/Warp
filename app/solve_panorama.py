"""Run the spherical camera worker inside Warp's cancellable project process."""

from __future__ import annotations

import json
from pathlib import Path

from panorama.pipeline import reconstruct
from studio_config import json_read


def progress(i, n, text):
    print("PANORAMA " + json.dumps([i, n, text]), flush=True)


def main():
    job = json_read(Path("job.json"))
    if len(job["sources"]) != 1:
        raise ValueError("Choose a single, stitched 2:1 panorama video.")
    path = Path(job["sources"][0]).resolve(strict=True)
    reconstruct(path, Path("scene"), job, progress)


if __name__ == "__main__":
    main()
