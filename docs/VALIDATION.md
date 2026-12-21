# Closed-loop checks

These are individual runs on the Waymo reconstruction `113792265837_0_200` with HUGSIM rendering, UniAD inference and iLQR control. The [run guide](RUN.md) includes commands for each layout. The scene decisions were scripted. Recovery used the Responses SDK with a local mock. No live model was evaluated.

| Layout | Steps | Collision steps | Sampled gap | Interpolated gap | Terminal event |
| --- | ---: | ---: | ---: | ---: | --- |
| Cone corridor | 224 | 0 | 0.764 m | 0.764 m | complete |
| Curbside delivery | 220 | 0 | 0.832 m | 0.831 m | complete |
| Recovery, deliberate obstruction | 1 | 1 | 0.000 m | 0.000 m | foreground collision |
| Recovery, revised layout | 217 | 0 | 1.036 m | 1.035 m | complete |
| Work zone from the shortlist | 213 | 0 | 0.590 m | 0.590 m | complete |

The corridor drive crossed all eight gates. The recovery test first placed a cone in the path to check failure feedback. The revised drive restarted from the initial pose. The work zone uses the dataset's `barrel_0001`, `road_work_barrier_fence_0007` and `delivery_van_0000`.

The pass criteria require route completion, no sampled foreground or background collisions and a minimum foreground clearance of 0.5 m. The gap measures the horizontal distance between the ego rectangle and the nearest inserted object box. For a second check, we recomputed these distances from the saved placements and local dimensions, subdividing every interval between recorded poses into ten equal steps with linear position and yaw interpolation. Background checks use scene points at simulator steps. This test does not establish continuous collision freedom or real-world safety.

## What changed

- The converter applies the same rigid frame rotation to Gaussian centers and their scalar-first quaternions. It centers transformed bounds at the requested placement point. Earlier versions centered by mean position and retained source quaternions.
- The van and bench scales now live in the shared catalog. The examples use a placement multiplier of one. Rebuild any previously converted runtime directories.
- All 600 source PLYs passed hash and geometry checks. The 96 shortlisted objects also went through checkpoint conversion, finite tensor checks and readback of `wlh.json`. Five distinct objects appear in the drives above. Nominal scale and orientation estimates remain subject to camera review.

Run `python -m pytest -q tests` for the CPU regression suite. [Geometry tests](../tests/test_asset_geometry.py) cover anisotropic covariance, asymmetric bounds, rotated footprint containment and the three selection modes. The [dataset guide](https://huggingface.co/datasets/Zaiyi/LATTE-SAM3D-600/blob/main/resources/SAM3D_600/README.md) describes how candidates were screened.
