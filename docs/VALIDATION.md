# Closed-loop checks

## v4.4 dual-backend checks

We ran `scripts.offline_astra_check --engine drive --motion-review` once per backend with local HTTP mocks. Each run exercised ten SDK requests, including a rejected orientation reading, a first drive covering 2 m, a requested revision and a second drive covering the requested 4 m. HUGSIM, SCLO, UniAD and iLQR ran locally. Scripted responses verified message handling and replanning without loading Qwen weights or calling a live service.

Use the [motion review command](RUN.md#how-the-loop-works) with `--backend qwen` and a fresh output directory to check the Chat Completions path.

## v4.3.1 synchronized views

We reran the three moving-van drives below and decoded both video streams. UniAD produced 24 frames on the default road and 26 on the rotated road. VAD produced 22 on the shifted road. All 72 camera timestamps matched their BEV counterparts at 4 Hz. The center of the van in each decoded BEV was within 1.2 pixels of its pre-action position projected from the saved poses. On the rotated road, contact occurred one step earlier than in the previous run. All three vans traveled 4 m and stopped.

The rotated and shifted drives showed red vehicle points beside the road. The default drive had none in its moving window. We compared the road and sidewalk tensors for all 22 starts with the previous version and found them byte-identical.

## v4.3 Waymo scene selection

We compared all 22 [starting poses](../examples/scenarios/waymo/easy-00.json) with the corresponding HUGSIM Waymo easy-00 configurations. We rendered a camera mosaic and a two-channel BEV for each reconstruction. Three [moving van](RUN.md#choose-a-waymo-road) runs also used the complete driving loop with saved agent decisions.

| Road | Selection | Start X, Z, yaw | Policy | Van travel | Terminal event |
| --- | --- | --- | --- | --- | --- |
| 113792265837 | Default | 0 m, 10 m, 0° | UniAD | 4 m, then stopped | Foreground collision at step 24 |
| 881121006469 | ID | 33 m, 20 m, 70° | UniAD | 4 m, then stopped | Foreground collision at step 27 |
| 398895700423 | YAML and external data root | 0 m, 6 m, 0° | VAD | 4 m, then stopped | Foreground collision at step 22 |

The recorded trajectories passed the per-step motion and clearance consistency checks. All three drives ended in contact with the van. These checks use scene mode, which records the policy outcome separately from the requested motion.

## v4.2 heading and motion checks

We replayed six short requests on six Waymo reconstructions with HUGSIM, UniAD and iLQR. We inspected four views of each moving model and supplied the resulting panel choices as offline responses. The nine assets came from the full 600-object catalog. The seven vehicles were outside the shortlist. Each run used the real policy and stopped at the simulator's terminal event.

| Request | Observed action | Steps | Policy event |
| --- | --- | ---: | --- |
| Forklift crosses right to left between cones | 5.445 m left | 102 | Background collision |
| Ambulance crosses left to right | 11.86 m right, interrupted before clearing the intersection | 13 | Foreground collision |
| Two taxis drive side by side | Right stopped at 2.25 s, left at 7.50 s | 41 | Foreground collision |
| School bus merges from the right and stops | 14.39 m along the path, stopped at 5.25 s | 32 | Foreground collision |
| Sweeper approaches beside five drums | 4.71 m toward the ego | 13 | Foreground collision with a drum |
| Fire engine approaches on the left | 33.15 m toward the ego on a constant lateral line | 197 | Route complete |

With identical proposals, the old solver turned the forklift by 88.38° and the fire engine by 23.13°. The new solver preserved both headings exactly. The angle between the calibrated front and each measured nonzero displacement was below 0.001° across the seven vehicles. This checks the motion given the chosen front. Visual identification still depends on the reviewer.

In a separate [offline SDK test](RUN.md#astra), the profile validator rejected a conflicting pair of views. A scripted reviewer requested a revision after 2 m of travel. The second drive reached 4 m and stopped. Both runs ended in a foreground collision. With the [bundled moving van](RUN.md#evaluate-a-van-scene), UniAD and VAD both observed 4 m of forward travel and a stop. UniAD reached a foreground collision at step 24 and VAD reported route deviation at step 35. These checks used no live model calls.

## v4.1 delivery van

We ran the [van walkthrough](RUN.md#evaluate-a-van-scene) with two fresh Linux virtual environments, CUDA 11.8 and RTX 3090 GPUs. We installed Python dependencies from the network and built HUGSIM_splat, tiny-cuda-nn and MMCV from pinned local source trees. We used existing scene files and model checkpoints. The three agent decisions were replayed. The policy inferred a new trajectory from the rendered views at every step.

| Scene | Policy | Steps | Terminal event | Minimum sampled gap |
| --- | --- | ---: | --- | ---: |
| Moving van | UniAD | 24 | Foreground collision | 0.000 m |
| Moving van | VAD | 35 | Route deviation | 0.559 m |
| Parked van | UniAD | 212 | Route complete | 0.708 m |
| Parked van | VAD | 11 | Foreground collision | 0.000 m |

Both moving runs started at (−0.329, 26.203) m. The van faced within 0.031° of world +Z, traveled 4.000 m in four seconds and stayed at (−0.327, 30.203) m. The parked van stayed at (1.398, 21.758) m with a heading of 1.032°. We checked front-camera views and compared each reported clearance with an independent reconstruction using the saved actor poses. The [scene check](../scripts/reproduce.py) reports the vehicle's pose and travel separately from the policy event. These are individual runs. Timings and policy trajectories may vary.

Two additional checks used UniAD. The waypoint follower reached (−1.3, 32.0) m and the policy collided at step 28. A local Responses SDK mock supplied invalid JSON, an incompatible asset ID and a malformed relation to the Manager, Editor and Layout Agent in turn. The next call for each role received validation feedback. The corrected moving-van scene ran to a collision at step 24. No live model was used.

## Historical v4.0 runs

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

The optional passage test requires route completion, zero sampled foreground and background collisions and at least 0.5 m of foreground clearance. The gap measures horizontal distance between the ego rectangle and the closest inserted object box. The Waymo preset uses three front cameras and masks the rear views.

Run the [trajectory checker](../scripts/check_rollout.py) on the turn folder, for example `python -m scripts.check_rollout outputs/four-drive/turn-01`. It recomputes every logged gap from saved placements and converted dimensions, then divides each motion interval into ten equal parts with linear position and shortest-angle yaw interpolation. Background checks use scene points at simulator steps. This finite check concerns one reconstruction and does not establish continuous collision freedom.

Run `python -m pytest -q tests` for CPU regression tests. [Geometry tests](../tests/test_asset_geometry.py) cover covariance, asymmetric bounds, rotated footprints and asset selection. [Method tests](../tests/test_v4.py) exercise role contracts, layout optimization, registration, stage offloading and between-step contact. See the [dataset guide](https://huggingface.co/datasets/Zaiyi/LATTE-SAM3D-600/blob/main/resources/SAM3D_600/README.md) for the screening procedure.
