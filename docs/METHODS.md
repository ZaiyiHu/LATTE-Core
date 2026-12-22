# From a prompt to a drive

[Paper](https://doi.org/10.1145/3767308.3835614) · [GPU setup](RUN.md) · [Build an asset](IGAC.md) · [Validation](VALIDATION.md)

## Paper to code

| Stage | What happens | Where to look |
| --- | --- | --- |
| §3.1 Manager | Group objects by category, quantity, region and motion. | [Role contracts](../agents/team.py) · `plan.json` |
| §3.1 Scene Editor | Assign a calibrated asset to each slot. Build missing assets from supplied references with `--igac`. | [Registry](../scripts/install_sam3d_bank.py) · `asset.json` |
| §3.2 Image-Grounded Asset Construction (IGAC) | Rank reference captions, localize the object, segment it with SAM 3 and reconstruct it with SAM 3D Objects. | [Image workflow](IGAC.md) |
| §3.1 Layout Agent | Use camera views and a semantic bird’s-eye view (BEV) to propose poses, motion and spatial constraints. | [Planner](../agents/autoplan.py) · `initial.json` |
| §3.3 Structurally Coherent Layout Optimization (SCLO) | Optimize the layout and check each footprint. | [Solver](../agents/sclo.py) · `sclo.json` |
| Closed loop | Render the scene, run UniAD or VAD with iLQR, review the drive and revise the layout if needed. | [Simulation](../sim/run.py) · `drive/rollout.json` |

The agents share a backend. [Qwen3-VL-32B](RUN.md#qwen3-vl-32b) uses Chat Completions and [Astra](RUN.md#astra) uses Responses. Replay reads saved agent decisions. The examples use [Waymo reconstructions](RUN.md#choose-a-waymo-road).

## Run SCLO on CPU

Use Python 3.11 or 3.12 in a fresh environment at the repository root.

```bash
python -m pip install pip==25.2
python -m pip install -r requirements-cpu.txt plyfile==1.1.3 openai==2.7.1
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
python -m agents.autoplan --backend replay --plan examples/sclo_plan.json --responses examples/sclo_review.json --out outputs/four --prompt "Place four spaced cones on the right side of the road."
python -m pytest -q tests
```

The first two cones start 0.35 m apart on a synthetic road. The spacing rule requests 1.4 m between centers. In `outputs/four/turn-01/`, compare `initial.json` with `proposal.json` and check costs, coverage and residuals in `sclo.json`. Expect `toy_pass`.

## Run SCLO in HUGSIM

Complete [setup steps 1 and 2](RUN.md#1-install-the-two-environments). In the simulator environment, replay the [plan](../examples/sclo_plan.json) and [layout decisions](../examples/sclo_review.json). SCLO, rendering, policy inference and control run locally.

```bash
python -m scripts.install_sam3d_bank
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m agents.autoplan --backend replay \
  --plan examples/sclo_plan.json --responses examples/sclo_review.json \
  --engine drive --goal passage --ad-cuda "$POLICY_GPU" --out outputs/four-drive \
  --prompt "Place four spaced cones on the right side of the road."
python -m scripts.check_rollout outputs/four-drive/turn-01
```

Look for `drive_pass` in `history.json` and play `turn-01/drive/video.mp4`. For a preview, use `--engine render` and skip the rollout check.

## Optimization and review

The [BEV](../agents/surface.py) bins Gaussian centers in 0.2 m cells. Purple marks road, pink marks sidewalk and black marks unknown areas. Parking shares the road channel. Red points show [vehicles in the reconstruction](../sim/renderer.py) with semantic IDs 13–19 and opacity above 0.2. They provide context in the maps and [BEV video](../sim/bev.py). The optimizer uses the two ground channels.

SCLO adjusts X, Z and normalized sine/cosine pairs with Adam for up to 200 steps at a learning rate of 0.05.

| Term | Weight | Measurement |
| --- | ---: | --- |
| Boundary | 10 | Squared corner distances outside the layout bounds |
| Collision | 5 | Oriented box penetration, including the initial ego and a 3 cm margin |
| Region | 10 | Semantic support over a 5 × 5 footprint grid |
| Relations | 5 | Weighted residuals from the [spatial rules](../agents/traffic_dsl.py) |
| Distance | 1 | Distance to the target region, providing gradients outside labeled cells |

Rules refer to objects as `o1`, `o2` and so on, in assignment order. Put spacing values under `params`. The planner checks the best iterate for overlaps, boundary violations, mean target support below 0.5 and conflicting directions. Revisions retain the asset bindings and the first valid rule set.

[The Ego-Impact Score](../latte_eval/eis.py) combines corridor overlap, visibility and proximity. `eis.json` uses the initial straight reference. For static layouts, `eis_rollout.json` also uses the driven trajectory. Set `--min-eis` for a pre-drive threshold. Use `--goal scene` to evaluate the requested scene or `--goal passage` to require route completion and clearance.

## Directions and motion

The initial ego is at (0, 10) m. X points right and Z forward. In a [layout response](../examples/moving_van_lane_review.json), use `heading_deg` for the physical direction. Forward is 0°, left +90°, right −90° and oncoming 180°. Use `lift_m` for extra height above ground.

Alternatively, `yaw` gives the raw placement rotation in radians. [Heading conversion](../agents/heading.py) accounts for the asset’s calibrated axis at zero yaw. A van with `front_-X` points forward at yaw −π/2. A bench with `seat_-Z` faces forward at yaw π. Direction rules require a known axis. SCLO locks explicit headings and constant travel directions. Inspect `heading_rad` and `shift_m` in `sclo.json`.

For a moving group, set `motion` in the [Manager plan](../examples/moving_van_plan.json) to `constant` or `waypoints`. Add the corresponding motion object to the layout. Omit both fields for static assets.

```json
{"type":"constant","speed_mps":1.0,"duration_s":4.0}
```

```json
{"type":"waypoints","speed_mps":1.5,"waypoints":[[1,20],[0.6,24],[0,28]]}
```

Start the path near the proposed position and omit heading and yaw for waypoints. The [controller](../sim/motion.py) derives the heading from the path. SCLO translates the entire path with its start. Motion plans default to a 0.5 m shift limit, adjustable with `max_shift_m`. The renderer updates the splats and collision box together. Compare the forecast and observed travel in `motion.json`.
