"""Registration for synchronized, undistorted Helios surface measurements.

All lengths are in mm except the input uint16 backgrounds (quarter-mm).
Use fixed, independently validated camera-to-reference transforms. There is
no fitting of rig geometry to the animal during registration.
"""

import ast
from itertools import combinations

import cv2
import numpy as np

from .registration import estimate_rigid_transform

TORSO = frozenset(
    (
        "back_bottom",
        "back_middle_lower",
        "back_middle_upper",
        "back_top",
        "left_hip",
        "right_hip",
        "left_shoulder",
        "right_shoulder",
    )
)


def fit_trimmed_rigid(source, target):
    """Fit R, t for source @ R.T + t using independent matched 3-D targets.

    Supply at least 30 finite pairs distributed over the working volume.
    Refit six times retaining the closest 80%. Check independent residuals
    before deploying. Trimming cannot fix a bad initial correspondence set.
    """
    a, b = np.asarray(source, float), np.asarray(target, float)
    if a.ndim != 2 or a.shape[1] != 3 or a.shape != b.shape:
        raise ValueError("Expected matching N x 3 arrays")
    if len(a) < 30 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Need at least 30 finite pairs")
    keep = np.ones(len(a), bool)
    for _ in range(6):
        for cloud in (a[keep], b[keep]):
            if np.linalg.matrix_rank(cloud - cloud.mean(0)) < 2:
                raise ValueError("Collinear calibration targets")
        rotation, translation = estimate_rigid_transform(a[keep], b[keep])
        error = np.linalg.norm(a @ rotation.T + translation - b, axis=1)
        keep = error <= np.percentile(error, 80)
    return rotation, translation


def _transforms(cameras, transforms):
    """Parse the existing TOML format keyed by repr((source, reference))."""
    result = {}
    references = set()
    for key, pair in transforms.items():
        try:
            names = ast.literal_eval(key)
        except (ValueError, SyntaxError) as exc:
            raise ValueError("Invalid transform key") from exc
        if (
            not isinstance(names, tuple)
            or len(names) != 2
            or not all(isinstance(name, str) for name in names)
        ):
            raise ValueError("Expected a (source, reference) camera key")
        source, reference = names
        if source in result:
            raise ValueError("Repeated source camera")
        references.add(reference)
        rotation, shift = (np.asarray(item, float) for item in pair)
        if (
            rotation.shape != (3, 3)
            or shift.shape != (3,)
            or not np.isfinite(shift).all()
            or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5)
        ):
            raise ValueError(f"{source} needs a proper rigid transform in mm")
        if source == reference and not (
            np.allclose(rotation, np.eye(3)) and np.allclose(shift, 0)
        ):
            raise ValueError("The reference transform must be identity")
        result[source] = (rotation, shift)
    if (
        set(result) != set(cameras)
        or len(references) != 1
        or not references.issubset(result)
    ):
        raise ValueError(
            "Supply one transform per camera to the same recorded reference"
        )
    rotations, shifts = zip(*(result[c] for c in cameras))
    return cameras.index(references.pop()), np.stack(rotations), np.stack(shifts)


def _reference_floor(background, inv_k):
    """Fit the dominant 300-480 mm floor, excluding closer walls on this rig."""
    z = background[::4, ::4]
    y, x = np.indices(z.shape) * 4
    bins = np.arange(300, 481, 4)
    values = z[(z > bins[0]) & (z < bins[-1])]
    peak = bins[np.histogram(values, bins=bins)[0].argmax()] + 2
    near = np.abs(z - peak) < 24
    if len(values) < 0.25 * z.size or near.sum() < max(30, 0.25 * z.size):
        raise ValueError("Insufficient support for a 300-480 mm reference floor")
    rays = np.column_stack((x[near], y[near], np.ones(near.sum()))) @ inv_k.T
    points = rays * z[near, None]
    keep = np.ones(len(points), bool)
    for _ in range(6):
        center = points[keep].mean(0)
        centered = points[keep] - center
        normal = np.linalg.eigh(centered.T @ centered)[1][:, 0]
        if normal[2] < 0:
            normal *= -1
        distance = center @ normal
        residual = abs(points @ normal - distance)
        keep = residual <= np.percentile(residual, 80)
    if normal[2] < 0.9 or np.median(residual) > 5:
        raise ValueError("Unreliable reference floor. Check background units and tilt.")
    right = np.array([1.0, 0.0, 0.0]) - normal[0] * normal
    right /= np.linalg.norm(right)
    return np.stack([right, np.cross(normal, right), normal]), distance


def _fuse(xyz, score, eligible):
    """Reject the entire set when any eligible pair disagrees by over 15 mm."""
    count = eligible.sum(axis=0)
    maximum = np.zeros(count.shape)
    for i, j in combinations(range(len(xyz)), 2):
        distance = np.linalg.norm(xyz[i] - xyz[j], axis=-1)
        maximum = np.maximum(maximum, np.where(eligible[i] & eligible[j], distance, 0))
    conflict = maximum > 15
    weight = np.where(eligible & ~conflict, score, 0).astype(float) ** 2
    weight /= np.maximum(weight.sum(axis=0), 1e-12)
    merged = (np.where(eligible[..., None], xyz, 0) * weight[..., None]).sum(axis=0)
    merged[(count == 0) | conflict] = np.nan
    status = np.where(conflict, 4, count).astype(np.uint8)
    return merged, status, weight, np.where(count >= 2, maximum, np.nan)


class SurfaceRig:
    """Hold calibrated geometry across chunks. Camera order is explicit.

    All per-camera inputs are dictionaries keyed by the full camera name.
    transforms is a parsed camera-pair TOML table including the identity.
    """

    def __init__(self, cameras, intrinsics, distortion, backgrounds, transforms):
        self.cameras = tuple(cameras)
        if not 1 <= len(self.cameras) <= 3 or len(set(self.cameras)) != len(
            self.cameras
        ):
            raise ValueError("Expected one to three distinct cameras")
        self.ref, self.rotations, self.translations = _transforms(
            self.cameras, transforms
        )
        self.background = []
        self.inv_k = []
        for name in self.cameras:
            k = np.asarray(intrinsics[name], float)
            dist = np.asarray(distortion[name], float).ravel()
            raw = np.asarray(backgrounds[name])
            if (
                raw.ndim != 2
                or raw.dtype != np.uint16
                or not raw.size
                or (self.background and raw.shape != self.background[0].shape)
            ):
                raise ValueError("Expected equally sized uint16 quarter-mm backgrounds")
            if (
                k.shape != (3, 3)
                or not np.isfinite(k).all()
                or not np.allclose(k[2], [0, 0, 1])
                or min(k[0, 0], k[1, 1]) <= 0
                or not np.isclose(k[0, 1], 0)
                or not np.isclose(k[1, 0], 0)
                or dist.size not in (4, 5, 8, 12, 14)
                or not np.isfinite(dist).all()
            ):
                raise ValueError(f"Invalid intrinsics or distortion for {name}")
            self.inv_k.append(np.linalg.inv(k))
            # Match registration_pipeline's nearest-even rounding in sensor units.
            warped = cv2.undistort(raw.astype(np.float64), k, dist)
            self.background.append(np.rint(warped) / 4.0)
        self.basis, self.distance = _reference_floor(
            self.background[self.ref], self.inv_k[self.ref]
        )

    def _project(self, view, measurements):
        """Back-project along subpixel rays. Match pipeline truncation for TIFF lookup."""
        x, y, height, _ = np.moveaxis(measurements, -1, 0)
        background = self.background[view]
        h, w = background.shape
        valid = (
            np.isfinite(measurements[..., :3]).all(-1)
            & (x >= 0)
            & (x < w)
            & (y >= 0)
            & (y < h)
            & (height > 0)
        )
        u, v = np.where(valid, x, 0), np.where(valid, y, 0)
        depth = background[v.astype(int), u.astype(int)] - height
        rays = np.stack((u, v, np.ones_like(v)), axis=-1) @ self.inv_k[view].T
        return rays * np.where(valid & (depth > 0), depth, np.nan)[..., None]

    def _offsets(self, xyz, anchors, mode):
        """Subtract only well-supported translations, never a per-frame rotation."""
        offsets = np.zeros((*xyz.shape[:2], 3))
        support = np.zeros(xyz.shape[:2], np.uint8)
        if mode == "static":
            return offsets, support
        for view in range(len(self.cameras)):
            if view == self.ref:
                continue
            delta = xyz[view] - xyz[self.ref]
            use = (
                anchors[view]
                & anchors[self.ref]
                & (np.linalg.norm(delta, axis=-1) < 18)
            )
            support[view] = use.sum(axis=1)
            good = support[view] >= 3
            if not good.any():
                continue
            median = np.nanmedian(
                np.where(use[good, :, None], delta[good], np.nan), axis=1
            )
            offsets[view, good] = np.clip(median, [-8, -8, -5], [8, 8, 5])
        if mode == "planar":
            normal = self.basis[2]
            offsets -= (offsets @ normal)[..., None] * normal
        return offsets, support

    def register(
        self, xy_height_score, review_bits, suspect, node_names, mode="static"
    ):
        """Fuse V x T x K x 4 [u, v, local height, score] with V x T x K QC.

        A nonzero review flag always excludes a point. A recovered suspect
        may contribute to its own fusion, never to camera alignment. Status
        0 means missing, 1-3 count contributing views and 4 means conflict.
        Offsets are subtracted in the optical reference frame, before fusion.
        """
        if mode not in ("static", "planar", "bounded"):
            raise ValueError("Use static, planar or bounded registration")
        data = np.asarray(xy_height_score, float)
        flags, suspect = np.asarray(review_bits), np.asarray(suspect)
        names = tuple(node_names)
        if (
            data.ndim != 4
            or data.shape[0] != len(self.cameras)
            or data.shape[2:] != (len(names), 4)
            or not names
            or len(set(names)) != len(names)
            or flags.shape != data.shape[:-1]
            or suspect.shape != flags.shape
            or flags.dtype.kind not in "iu"
            or suspect.dtype != bool
        ):
            raise ValueError(
                "Expected aligned V x T x K x 4 measurements, QC and unique nodes"
            )
        local = np.stack([self._project(i, obs) for i, obs in enumerate(data)])
        xyz = (
            local @ self.rotations[:, None].swapaxes(-1, -2)
            + self.translations[:, None, None]
        )
        height, score = data[..., 2], data[..., 3]
        eligible = (
            (flags == 0)
            & np.isfinite(xyz).all(-1)
            & np.isfinite(score)
            & (score >= 0.4)
        )
        anchors = (
            eligible
            & ~suspect
            & (score >= 0.6)
            & (height >= 12)
            & (height <= 60)
            & np.array([name in TORSO for name in names])
        )
        offsets, support = self._offsets(xyz, anchors, mode)
        merged, status, weight, maximum = _fuse(
            xyz - offsets[:, :, None], score, eligible
        )
        floor = (merged @ self.basis.T - [0, 0, self.distance]) * [1, -1, -1]
        local_height = (weight * np.where(eligible, height, 0)).sum(0)
        local_height[~np.isfinite(merged[..., 2])] = np.nan
        return {
            "camera_xyz_mm": local,
            "frame_offset_mm": offsets,
            "offset_support": support,
            "weight": weight,
            "status": status,
            "max_pair_mm": maximum,
            "common_xyz_mm": merged,
            "floor_xyz_mm": floor,
            "local_height_mm": local_height,
        }
