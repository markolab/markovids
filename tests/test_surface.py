"""The new surface path keeps original camera observations and abstains explicitly."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from markovids.pcl.surface import SurfaceRig, fit_trimmed_rigid

NAMES = ["left_hip", "snout", "back_middle_lower", "right_shoulder", "back_top"]
CAMERAS = ["ref", "left", "right"]


def calibration(cameras=CAMERAS):
    k = {c: np.array([[370.0, 0, 40], [0, 370, 32], [0, 0, 1]]) for c in cameras}
    dist = {c: np.zeros(5) for c in cameras}
    raw = {c: np.full((64, 80), 1600, np.uint16) for c in cameras}
    transforms = {str((c, "ref")): [np.eye(3), np.zeros(3)] for c in cameras}
    return k, dist, raw, transforms


def observations(t=1):
    xyhs = np.tile([40.0, 32.0, 30.0, 0.9], (3, t, len(NAMES), 1))
    flags = np.zeros(xyhs.shape[:-1], np.uint8)
    return xyhs, flags, flags.astype(bool)


def test_can_fit_rigid_clean_calibration_with_mismatches():
    source = np.random.default_rng(66).normal(size=(100, 3)) * 60
    rotation = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]])
    translation = np.array([13.0, -35.0, 5.0])
    target = source @ rotation.T + translation
    target[:13] += 60
    r, t = fit_trimmed_rigid(source, target)
    assert_allclose(r, rotation, atol=1e-11)
    assert_allclose(t, translation, atol=1e-11)
    with pytest.raises(ValueError, match="matching"):
        fit_trimmed_rigid(source[:, :2], target)
    with pytest.raises(ValueError, match="30"):
        fit_trimmed_rigid(source[:20], target[:20])
    with pytest.raises(ValueError, match="Collinear"):
        fit_trimmed_rigid(source * 0, target)


def test_camera_axes_conflict_missing_and_confidence():
    rig = SurfaceRig(CAMERAS, *calibration())
    x, flags, suspect = observations()
    x[:, 0, 0, :2] = [45, 34]
    x[2, 0, 1, 0] += 15.1
    x[1, 0, 2, 0] += 15
    x[:, 0, 2, 3] = [0.4, 0.8, 0.1]
    flags[1:, 0, 3] = [64, 1]
    x[0, 0, 4, 0] = np.nan
    x[1, 0, 4, 2] = 0
    x[2, 0, 4, 0] = 80
    out = rig.register(x, flags, suspect, NAMES)
    assert_allclose(out["common_xyz_mm"][0, 0], [5, 2, 370])
    assert_allclose(out["floor_xyz_mm"][0, 0], [5, -2, 30])
    assert_array_equal(out["status"], [[3, 4, 2, 1, 0]])
    assert_allclose(out["max_pair_mm"][0], [0, 15.1, 15, np.nan, np.nan])
    assert_allclose(out["weight"][:, 0, 2], [0.2, 0.8, 0])
    assert_allclose(out["common_xyz_mm"][0, 2], [12, 0, 370])
    assert_allclose(out["local_height_mm"], [[30, np.nan, 30, 30, np.nan]])
    assert_array_equal(out["weight"][:, :, [1, 4]], 0)
    assert np.isnan(out["floor_xyz_mm"][0, [1, 4]]).all()
    assert not out["frame_offset_mm"].any()


def test_only_agreeing_unflagged_unsuspected_torso_can_adjust_other_points():
    rig = SurfaceRig(CAMERAS, *calibration())
    x, flags, suspect = observations(6)
    x[1, ..., 0] += 10
    x[1, ..., 2] = 38
    x[2, ..., 0] += 20
    # Snout is never an anchor. Remove two more torso landmarks in each frame.
    suspect[1, 1:, 0] = True
    suspect[0, 1, 2] = True
    flags[0, 2, 2] = 128
    x[1, 3, 2, 3] = 0.59
    x[0, 4, 2, 2] = 11
    x[1, 5, 2, 0] = 61
    out = rig.register(x, flags, suspect, NAMES, "bounded")
    assert_array_equal(out["offset_support"][1], [4, 2, 2, 2, 2, 2])
    assert_allclose(out["frame_offset_mm"][1, 0], [8, 0, -5])
    assert_array_equal(out["frame_offset_mm"][1, 1:], 0)
    assert_array_equal(out["frame_offset_mm"][[0, 2]], 0)
    assert out["weight"][1, 1, 0] == 0  # all views conflict
    flags[2] = 8
    good = rig.register(x, flags, suspect, NAMES, "planar")
    assert good["weight"][1, 1, 0] > 0  # suspect itself can still fuse
    assert_allclose(good["frame_offset_mm"][1, 0], [8, 0, 0])


def test_planar_correction_preserves_height_on_a_tilted_floor_and_is_order_invariant():
    k, dist, raw, transforms = calibration()
    raw["ref"] += np.arange(80, dtype=np.uint16)[None, :] // 3
    x, flags, suspect = observations()
    x[1, ..., 0] += 6
    x[1, ..., 2] += 2
    rig = SurfaceRig(CAMERAS, k, dist, raw, transforms)
    static = rig.register(x, flags, suspect, NAMES)
    planar = rig.register(x, flags, suspect, NAMES, "planar")
    assert abs(rig.basis[2, 0]) > 0.02
    assert_allclose(planar["frame_offset_mm"] @ rig.basis[2], 0, atol=1e-12)
    assert_allclose(planar["floor_xyz_mm"][..., 2], static["floor_xyz_mm"][..., 2])
    other = SurfaceRig(CAMERAS[::-1], k, dist, raw, transforms)
    swapped = other.register(x[::-1], flags[::-1], suspect[::-1], NAMES, "planar")
    assert_allclose(swapped["common_xyz_mm"], planar["common_xyz_mm"])
    assert_allclose(swapped["weight"][::-1], planar["weight"])


def test_invalid_calibration_fails_closed():
    k, dist, raw, tr = calibration()
    ref = str(("ref", "ref"))
    for table in [
        {},
        {"bad syntax": []},
        {"42": []},
        {**tr, str(("ref", "left")): tr[ref]},
        {**tr, ref: [np.eye(3), np.ones(3)]},
        {**tr, ref: [np.diag([1, 1, -1]), np.zeros(3)]},
        {**tr, ref: [np.diag([1, 1, 0.99]), np.zeros(3)]},
    ]:
        with pytest.raises(ValueError):
            SurfaceRig(CAMERAS, k, dist, raw, table)
    with pytest.raises(ValueError, match="distinct"):
        SurfaceRig(["ref", "ref"], k, dist, raw, tr)
    with pytest.raises(ValueError, match="intrinsics"):
        SurfaceRig(CAMERAS, dict(k, ref=np.zeros((3, 3))), dist, raw, tr)
    with pytest.raises(ValueError, match="uint16"):
        SurfaceRig(CAMERAS, k, dist, dict(raw, ref=raw["ref"].astype(float)), tr)
    with pytest.raises(ValueError, match="floor"):
        SurfaceRig(CAMERAS, k, dist, dict(raw, ref=raw["ref"] // 4), tr)
    rig = SurfaceRig(CAMERAS, k, dist, raw, tr)
    with pytest.raises(ValueError, match="aligned"):
        rig.register(*observations(), ["same"] * 5)
    with pytest.raises(ValueError, match="static"):
        rig.register(*observations(), NAMES, "mean")


def test_background_rounds_both_half_steps_to_even_before_scaling():
    k, dist, raw, tr = calibration(["ref"])
    k["ref"][0, 0] = k["ref"][1, 1] = 32
    dist["ref"][0] = 0.125
    # Along y=32 the distorted x positions are 23.5 and 56.5 for x=24 and 56.
    raw["ref"][32, 23:25] = [1601, 1602]
    raw["ref"][32, 56:58] = [1600, 1601]
    original = raw["ref"].copy()
    rig = SurfaceRig(["ref"], k, dist, raw, tr)
    assert_array_equal(rig.background[0][32, [24, 56]], [400.5, 400.0])
    assert_array_equal(raw["ref"], original)


@pytest.mark.gt
def test_fixture_projection_matches_stored_camera_coordinates(gt_fixture):
    f = gt_fixture
    k, dist, raw = [dict(zip(f.cameras, data)) for data in (f.K, f.dist, f.bground)]
    tr = {
        str((cam, f.reference_camera)): [r, t]
        for cam, r, t in zip(f.cameras, f.refit_R, f.refit_t)
    }
    rig = SurfaceRig(f.cameras, k, dist, raw, tr)
    flags = np.zeros(f.gt_kp3d.shape[:-1], np.uint8)
    out = rig.register(f.gt_kp3d, flags, flags.astype(bool), f.node_names)
    xyz = out["camera_xyz_mm"]
    ok = np.isfinite(xyz).all(-1)
    assert ok.sum() > 4000
    assert_allclose(xyz[ok], f.gt_world[ok], atol=0.001)
    assert (out["status"] == 3).sum() > 200


def test_calibration_csv_uses_only_fit_rows_and_writes_a_readable_table(
    tmp_path, capsys
):
    import csv

    import toml

    from markovids.pcl import fit_surface_rig as tool

    path = tmp_path / "paired.csv"
    result = tmp_path / "candidate.toml"
    args = [str(path), "--reference", "ref", "--output", str(result)]
    points = np.random.default_rng(42).normal(size=(40, 3))
    delta = [40.0, 10.0, 3.0]
    with path.open("w", newline="") as stream:
        rows = csv.writer(stream)
        rows.writerow(tool.COLUMNS)
        for p in points:
            rows.writerow(["left", "fit", *p, *(p + delta)])
        for p in points[:5] + 10:
            rows.writerow(["left", "check", *p, *(p + delta + [3, 0, 4])])
    tool.main(args)
    assert "p95 5.000 mm" in capsys.readouterr().out
    names = ["left", "ref"]
    k, dist, bg, _ = calibration(names)
    rig = SurfaceRig(names, k, dist, bg, toml.load(result))
    assert_allclose(rig.translations[0], delta)
    with pytest.raises(FileExistsError):
        tool.main(args)


@pytest.mark.parametrize(
    "contents",
    [
        "wrong header",
        "",
        "ref,fit,1,2,3,1,2,3",
        "other,fit,1,2,3,1,nan,3",
        "other,fit,1,2,3,4,5,6",
    ],
)
def test_calibration_csv_rejects_bad_input(tmp_path, contents):
    from markovids.pcl.fit_surface_rig import COLUMNS, fit_table

    pairs = tmp_path / "pairs.csv"
    prefix = "" if contents == "wrong header" else ",".join(COLUMNS) + "\n"
    pairs.write_text(prefix + contents)
    with pytest.raises(ValueError):
        fit_table(pairs, "ref")
