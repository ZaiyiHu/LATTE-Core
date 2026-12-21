# Closed-loop checks for v4

We ran HUGSIM, UniAD and iLQR on the Waymo reconstruction `113792265837_0_200`. Each row records one rollout. The [presets](RUN.md#3-replay-the-bundled-examples) use fixed poses. The [SCLO example](METHODS.md#run-sclo-in-hugsim) replays agent proposals and optimizes them at run time. The recovery test uses the Responses SDK with scripted replies from a local HTTP server. The driving policy consumes newly rendered observations on every step. These runs do not measure live Astra performance.

| Layout | Steps | Collision steps | Sampled gap | Interpolated gap | Terminal event |
| --- | ---: | ---: | ---: | ---: | --- |
| Cone corridor | 224 | 0 | 0.740 m | 0.740 m | complete |
| Curbside delivery | 220 | 0 | 0.831 m | 0.831 m | complete |
| Work zone from the shortlist | 213 | 0 | 0.592 m | 0.592 m | complete |
| SCLO with bundled cones | 216 | 0 | 0.830 m | 0.822 m | complete |
| IGAC and SCLO with a new cone | 216 | 0 | 0.875 m | 0.868 m | complete |
| Recovery, deliberate obstruction | 1 | 1 | 0.000 m | 0.000 m | foreground collision |
| Recovery, revised layout | 217 | 0 | 0.874 m | 0.868 m | complete |

## What ran

- **Presets.** The corridor drive crossed all eight gates. The [work zone](RUN.md#replay-a-work-zone-from-the-shortlist) used `barrel_0001`, `road_work_barrier_fence_0007` and `delivery_van_0000` from the 96-object shortlist.
- **SCLO.** The first two cone centers started 0.35 m apart. With the bundled cone, the objective fell from 1.36168 to 0.00807. The final collision and spacing penalties were zero. With the newly reconstructed cone, the objective fell from 1.30082 to 0.00745.
- **[IGAC](IGAC.md).** MiniLM selected a cone from two locally supplied candidates. We supplied the crop box and mask prompt, ran SAM 3 and SAM 3D Objects, calibrated to a nominal height of 0.80 m and registered `traffic_cone_9000`. The four placements shared this new 326,048-point splat. Both staged and GPU-resident inference produced dimensions of 0.579 × 0.582 × 0.800 m to three decimals on an RTX 3090. The drive used staged inference. Supply your own reference photo to try this path. Shape and clearance will vary.
- **[Recovery](RUN.md#4-test-collision-recovery).** A cone deliberately blocked the initial path. After the first-step collision the mock received the failure feedback, supplied a revised proposal for the same eight objects and approved the new preview. The simulator restarted at the original pose. The six SDK calls covered the Manager, Scene Editor and two proposal/review pairs.

## How to verify a drive

We also started the Scene Editor with an empty bank and `--igac`. It built and registered the missing cone, bound the four slots, ran SCLO and reached `render_approved`. This separate integration check stopped at the preview. The IGAC drive in the table used the separately registered cone from the same reference.

Success requires route completion, zero sampled foreground and background collisions and at least 0.5 m of foreground clearance. The gap measures horizontal distance between the ego rectangle and the closest inserted object box. The Waymo preset uses three front cameras and masks the rear views.

Run the [trajectory checker](../scripts/check_rollout.py) on the turn folder, for example `python -m scripts.check_rollout outputs/four-drive/turn-01`. It recomputes every logged gap from saved placements and converted dimensions, then divides each motion interval into ten equal parts with linear position and shortest-angle yaw interpolation. Background checks use scene points at simulator steps. This finite check concerns one reconstruction and does not establish continuous collision freedom.

Run `python -m pytest -q tests` for CPU regression tests. [Geometry tests](../tests/test_asset_geometry.py) cover covariance, asymmetric bounds, rotated footprints and asset selection. [Method tests](../tests/test_v4.py) exercise role contracts, layout optimization, registration, stage offloading and between-step contact. See the [dataset guide](https://huggingface.co/datasets/Zaiyi/LATTE-SAM3D-600/blob/main/resources/SAM3D_600/README.md) for the screening procedure.
