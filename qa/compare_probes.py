"""Compare two qa/probe_trainer.py files and report the maximum absolute errors."""

import argparse
import json
from pathlib import Path

import numpy as np


def compare(reference: Path, candidate: Path) -> dict:
    """Keep a tighter bound on the forward pass than on parallel sums and solves."""
    maximum = {}
    with (
        np.load(reference, allow_pickle=False) as before,
        np.load(candidate, allow_pickle=False) as after,
    ):
        assert set(before.files) == set(after.files)
        for name in before.files:
            # Color and geometry derivatives include atomic additions. Their
            # summation order can change even across runs of the same executable.
            exact_stage = name.endswith(("_pixel", "_image"))
            tolerance = 1e-6 if exact_stage else 1e-4
            np.testing.assert_allclose(
                after[name], before[name], rtol=1e-5, atol=tolerance, equal_nan=False, err_msg=name
            )
            maximum[name] = float(np.max(np.abs(after[name] - before[name])))
    return maximum


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reference", type=Path)
    cli.add_argument("candidate", type=Path)
    args = cli.parse_args()
    print(json.dumps(compare(args.reference, args.candidate), indent=2))
