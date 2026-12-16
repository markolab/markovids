"""Fit a candidate rigid transform table from matched target positions in mm."""

import argparse
import csv
from pathlib import Path

import numpy as np
import toml

from .surface import fit_trimmed_rigid

COLUMNS = ("camera", "split", "x", "y", "z", "ref_x", "ref_y", "ref_z")


def fit_table(path, reference):
    """Return a camera-pair table and held-out 3-D errors for each source."""
    pairs = {}
    with Path(path).open(newline="") as stream:
        rows = csv.reader(stream)
        if tuple(next(rows, [])) != COLUMNS:
            raise ValueError("Expected CSV header " + ",".join(COLUMNS))
        for camera, split, *values in rows:
            if not camera or camera == reference or split not in ("fit", "check"):
                raise ValueError("Use a non-reference camera with split fit or check")
            point = np.asarray(values, float)
            if point.shape != (6,) or not np.isfinite(point).all():
                raise ValueError("Expected six finite coordinates per pair")
            pairs.setdefault(camera, {"fit": [], "check": []})[split].append(point)
    if not reference or not pairs:
        raise ValueError("Need a reference camera and matched target pairs")
    transforms = {str((reference, reference)): [np.eye(3).tolist(), [0.0, 0.0, 0.0]]}
    errors = {}
    for name, groups in pairs.items():
        if not groups["fit"] or not groups["check"]:
            raise ValueError(f"Supply independent fit and check pairs for {name}")
        fit, check = np.asarray(groups["fit"]), np.asarray(groups["check"])
        rotation, shift = fit_trimmed_rigid(fit[:, :3], fit[:, 3:])
        transforms[str((name, reference))] = [rotation.tolist(), shift.tolist()]
        residual = check[:, :3] @ rotation.T + shift - check[:, 3:]
        errors[name] = np.linalg.norm(residual, axis=1)
    return transforms, errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path, help="CSV with fields " + ",".join(COLUMNS))
    parser.add_argument("--reference", required=True, help="Full reference camera name")
    parser.add_argument("--output", required=True, type=Path, help="New candidate TOML")
    args = parser.parse_args(argv)
    transforms, errors = fit_table(args.pairs, args.reference)
    for name, values in errors.items():
        p50, p95 = np.percentile(values, [50, 95])
        print(f"{name}  held out {len(values)}  median {p50:.3f} mm  p95 {p95:.3f} mm")
    with args.output.open("x") as stream:
        toml.dump(transforms, stream)
    print("Candidate only. Review independent errors across positions and heights.")


if __name__ == "__main__":
    main()
