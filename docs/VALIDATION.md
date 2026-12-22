# Validation

## Moving van

> A delivery van ahead drives forward four metres, then stops in the lane.

We ran [the moving van example](RUN.md#evaluate-a-van-scene) on Waymo `113792265837_0_200` with the three bundled assets. We replayed saved agent decisions. Each policy planned from new HUGSIM observations at every step.

| Policy | Van motion | Camera / BEV frames | Policy outcome |
| --- | --- | ---: | --- |
| UniAD | 4 m forward, then stopped | 24 / 24 | Foreground collision |
| VAD | 4 m forward, then stopped | 35 / 35 | Route deviation |

Both runs returned `scene_evaluated`. Read `scene_check.json` for the requested motion and `drive/rollout.json` for the policy outcome. The two videos share the pre-action pose at 4 Hz. Running the [optional refinement](../bonus/README.md) separately produced a 24-frame front view for the UniAD run.

## Verify a drive

Run the checker on the turn directory. Add `--require-passage` to make a failed passage return a nonzero exit code.

```bash
python -m scripts.check_rollout outputs/moving-uniad/run/turn-01
```

The [checker](../scripts/check_rollout.py) recomputes foreground gaps from converted boxes, then samples ten substeps per interval. The simulator checks background collisions at each step. In `recheck.json`, `passed` evaluates passage, which requires route completion, no sampled collisions and at least 0.5 m of foreground clearance by default.

## Additional checks

| Feature | Test | Observation |
| --- | --- | --- |
| [Waymo scene selection](RUN.md#choose-a-waymo-road) | Rendered all 22 configured starts. Drove with rotated and shifted starts. | Camera and BEV timestamps matched. The van moved 4 m in each drive. |
| [Directions and motion](METHODS.md#directions-and-motion) | Replayed seven moving vehicles across six roads, including a crossing forklift and an approaching fire engine. | SCLO preserved their travel directions. |
| [IGAC](IGAC.md) | Selected one of two local cone references, supplied the crop and mask prompt, then ran SAM 3 and SAM 3D Objects. | The registered 0.80 m cone supported a four-object SCLO drive. |
| [Qwen and Astra adapters](RUN.md#how-the-loop-works) | Local HTTP mocks supplied decisions to both SDK paths. HUGSIM, UniAD and iLQR ran on GPU. | Each reviewer requested a revision after a 2 m drive. The second van traveled 4 m and stopped. |
| [Offline tests](RUN.md#8-cpu-environment-and-tests) | Run `python -m pytest -q tests`. | Covers role contracts, geometry, calibration, controllers and rollout checks. |

## Recorded passage examples

These earlier UniAD runs used the same default road. Each row reports a single rollout. The first two [presets](RUN.md#3-replay-the-bundled-examples) use saved poses. The [SCLO walkthrough](METHODS.md#run-sclo-in-hugsim) optimizes the proposal at runtime.

| Layout | Steps | Minimum interpolated foreground gap | Outcome |
| --- | ---: | ---: | --- |
| Cone corridor | 224 | 0.740 m | Route complete |
| Curbside delivery | 220 | 0.831 m | Route complete |
| SCLO with bundled cones | 216 | 0.822 m | Route complete |
| IGAC and SCLO with a new cone | 216 | 0.868 m | Route complete |
| [Recovery](RUN.md#4-test-collision-recovery), initial obstruction | 1 | 0.000 m | Foreground collision |
| Recovery, revised layout | 217 | 0.868 m | Route complete |
