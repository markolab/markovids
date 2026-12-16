# Rigid registration for Helios surface heights

Use `markovids.pcl.surface.SurfaceRig` with synchronized, undistorted views
of one animal. The geometry stays fixed across the recording. No camera
parameters are estimated from tethered landmarks. This entry point is
independent of the legacy `registration_pipeline`.

## Prepare a rig

Use full camera names exactly as recorded. Supply the original uint16
background TIFFs in quarter-millimeters and the intrinsics and distortion
used for the synchronized videos. Every transform maps source optical
coordinates in mm to the same recorded reference using `X @ R.T + t`.
Include its identity transform. Rotations must be orthonormal with determinant
+1. Averages of rotation matrices may fail this check.

Use independently measured 3-D target correspondences distributed across
the arena and across heights. Reserve separate placements for checking the
fit. Make a CSV with one source and matching reference observation per row.

```csv
camera,split,x,y,z,ref_x,ref_y,ref_z
left,fit,-35,10,350,65,10,350
left,check,-10,20,370,90,20,370
```

These two rows illustrate the format. Provide at least 30 finite fit pairs
per non-reference camera and independent check rows. Coordinates must be in
the optical frames of the respective cameras, in mm. Use the same physical
feature on both sides of every pair.

```sh
python -m markovids.pcl.fit_surface_rig pairs.csv --reference top --output candidate.toml
```

The fitter runs six rigid least-squares fits, trimming the largest 20% of
residuals between fits. It prints the median and 95th percentile of held-out
3-D errors per camera. A candidate file is never overwritten. Inspect residuals
by location and height before adopting it. Trimming cannot correct a camera
mix-up, scale error or systematic correspondence bias. Confirm absolute
height using a target at known elevations with and without the cable.

## Register a batch

```python
import toml
from markovids.pcl.surface import SurfaceRig

rig = SurfaceRig(cameras, intrinsics, distortion, backgrounds, toml.load("candidate.toml"))
out = rig.register(xy_height_score, review_bits, suspect, node_names, mode="static")
xyz = out["floor_xyz_mm"]
multi_view = (out["status"] == 2) | (out["status"] == 3)
```

`cameras` is an ordered list of one to three names. `intrinsics`,
`distortion` and `backgrounds` are dictionaries keyed by those names.
Supply arrays in camera, synchronized time, landmark order. Each measurement
is `[u_px, v_px, local_height_mm, score]`. The integer review mask and Boolean
suspect array have those same three axes. Keep the same rig for all batches.

- As in `registration_pipeline`, undistort the uint16 background in float64
  and round to the nearest sensor unit (ties to even) before dividing by
  four to obtain millimeters. Background lookup truncates XY.
  Rays use the original subpixel XY and positive optical depth equals the
  local background distance minus the recovered height.
- `static` applies only the supplied transforms. Try `planar` if horizontal
  drift remains. It projects a bounded translation onto the floor plane.
  `bounded` also permits vertical movement and can change measured heights.
  No mode interpolates missing observations.
- A shift needs at least three corresponding, unflagged, unsuspected back,
  hip or shoulder points with both scores at least 0.6, heights 12–60 mm
  and initial separation below 18 mm. Subtract the componentwise median
  difference clipped at ±8, ±8 and ±5 mm in reference axes before any
  plane projection. Otherwise the shift is zero. The reference never moves.
- A finite projection with zero review bits and score at least 0.4 can
  contribute to fusion. A suspect point can contribute to itself after
  recovery. It cannot anchor an offset. Any eligible pair over 15 mm apart
  invalidates that point. Otherwise fuse with normalized squared scores.

`status` is 0 for missing, 1–3 for the number of contributing views, or
4 for disagreement. Missing and conflicting positions have NaN coordinates
and zero weights. `max_pair_mm` is NaN without two eligible views.
`camera_xyz_mm` is per-camera optical XYZ. `common_xyz_mm` is fused reference
optical XYZ. `floor_xyz_mm` is right, up, toward the camera, with zero at
the perpendicular projection of the reference optical center onto the fitted
floor. `local_height_mm` averages the accepted camera-local height readings.
The plane fit assumes a dominant, nearly horizontal reference floor at
300–480 mm. Revalidate the geometry and thresholds on another rig.
