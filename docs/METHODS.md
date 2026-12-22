# From a request to an executable layout

[Paper](https://doi.org/10.1145/3767308.3835614) · [GPU setup](RUN.md) · [Build a missing asset](IGAC.md) · [Test records](VALIDATION.md)

## Run SCLO on CPU

Use Python 3.11 or 3.12 in a fresh environment on Linux or Windows. Run these commands at the repository root. The dedicated CPU wheel index is for this environment only.

```bash
python -m pip install pip==25.2
python -m pip install -r requirements-cpu.txt plyfile==1.1.3
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
python -m agents.autoplan --backend replay --plan examples/sclo_plan.json --responses examples/sclo_review.json --out outputs/four --prompt "Place four spaced cones on the right side of the road."
python -m pytest -q tests
```

Open `outputs/four/turn-01/`. Compare `initial.json` and `proposal.json`. The first two centers start 0.35 m apart. A spacing rule requests 1.4 m between centers. Check the initial and final costs, per-object coverage and relation residuals in `sclo.json`. The CPU example uses the bundled calibrated box dimensions, a synthetic road and a straight-line ego. Expect `toy_pass`.

## Run SCLO in HUGSIM

Complete [steps 1 and 2](RUN.md#1-install-the-two-environments) and activate the simulator environment. Install the bundled bank once in a fresh directory. Re-running the installer verifies existing conversion receipts.

```bash
python -m scripts.install_sam3d_bank
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m agents.autoplan --backend replay \
  --plan examples/sclo_plan.json --responses examples/sclo_review.json \
  --engine drive --goal passage --ad-cuda "$POLICY_GPU" --out outputs/four-drive \
  --prompt "Place four spaced cones on the right side of the road."
```

The Manager and Scene Editor decisions come from [the plan](../examples/sclo_plan.json). The [layout transcript](../examples/sclo_review.json) supplies the initial poses and review decision. SCLO, splat rendering, UniAD inference and iLQR control run during execution. Check `history.json` for `drive_pass` and inspect `turn-01/drive/video.mp4`. Use `--engine render` instead of `--engine drive` for a preview. For a new request, choose [Qwen3-VL-32B](RUN.md#qwen3-vl-32b) or [Astra](RUN.md#astra).

For an independent check of the recorded foreground clearance, run the following from the repository root. The checker uses the actual converted dimensions. It compares every logged clearance and samples ten substeps between successive poses, including the start. Background collisions remain simulator-step checks.

```bash
python -m scripts.check_rollout outputs/four-drive/turn-01
```

## Paper to code

| Paper stage | v4 implementation | Inspect |
| --- | --- | --- |
| Section 3.1 Manager | Parse intent into ordered category, quantity and semantic region groups | [Role contracts](../agents/team.py), `plan.json` |
| Section 3.1 Scene Editor | Bind an asset ID to each slot. Request IGAC for missing categories with a supplied reference spec | [Registry](../scripts/install_sam3d_bank.py), `asset.json` |
| Section 3.2 IGAC | Candidate retrieval, crop and prompt localization, SAM 3 mask, SAM 3D Gaussian reconstruction, calibration | [Image workflow](IGAC.md) |
| Section 3.1 Layout | Propose positions, rotation, scale, lift and relations from the camera mosaic and semantic BEV | [Planner](../agents/autoplan.py), `initial.json` |
| Section 3.3 SCLO | Optimize the full proposal and check footprint validity before rendering | [Solver](../agents/sclo.py), [traffic DSL](../agents/traffic_dsl.py) |
| Rollout | Review, drive, score and replan from the initial pose on failure | [Simulation](../sim/run.py), [EIS](../latte_eval/eis.py) |

The research tree used `manager_agent.py`, `scene_editor_agent.py` and the layout task runner. The release separates these roles within a shared Responses client. The original traffic DSL and pose kernels were ported from `traffic_dsl.py` and `scripts/test_diff_layout_opt.py`. Network clients, role prompts, rendering adapters and orchestration were rebuilt for this smaller distribution. [Choose a Waymo road](RUN.md#choose-a-waymo-road) by ID or pass a scenario YAML. The paper's multi-dataset experiments and aggregate tables require additional inputs and evaluation runs.

## Optimization and review

Positions are in metres in the initial ego frame. X points right and Z points forward. Positive yaw rotates local +X toward layout +Z. The height comes from ground contact plus the requested lift. Width and length follow local X and Z. The Editor passes calibrated facing hints at zero yaw to the Layout Agent. Unknown directions remain unknown.

The [BEV projection](../agents/surface.py) bins ground and sidewalk Gaussian centers at 0.2 m resolution. Purple denotes road, pink denotes sidewalk and black denotes unsupported cells. Parking shares the road channel in this Waymo preset. The road-edge hints in `ground.json` are percentile estimates.

The [renderer](../sim/renderer.py) reads the reconstruction and ground layers before inserting any assets. It keeps finite centers whose most likely semantic ID is 13 through 19 and whose sigmoid opacity exceeds 0.2. These red points appear in both agent maps and the [moving BEV](../sim/bev.py). The layout frame starts with the ego at (0, 10) facing +Z. The SCLO tensor retains its two original channels. Native points provide visual context and have no independent controller or instance track.

The optimizer updates X, Z and normalized sine/cosine pairs with Adam for up to 200 steps at a learning rate of 0.05. It minimizes four terms from equations 8–15.

- **Boundary** sums squared distances of all four corners outside the scene rectangle.
- **Collision** uses separating-axis penetration for oriented rectangles. The release includes the initial ego and a 3 cm margin.
- **Region** averages semantic support over a 5 × 5 footprint grid. A distance field supplies gradients away from the labeled cells.
- **Relations** combine weighted `spacing`, `keep_clear`, `in_region`, `near_edge`, `align_with_lane`, `align_with` and `point_towards` terms. See [the schemas](../agents/traffic_dsl.py). IDs `o1`, `o2` and so on follow assignment order. Direction rules use calibrated front, travel or seat axes. The forward reference and ego corridor are fixed in the initial ego frame. Spacing parameters belong under `params`. Unknown or misplaced fields trigger feedback.

The weights are 10, 5, 10 and 5, plus unit weight on the distance term. The planner checks the lowest-cost iterate for overlap, out-of-bounds footprints, mean target support below 0.5 and conflicting direction rules. Other relations remain soft. Revisions keep the object bindings and the first valid rule set.

`eis.json` measures impact along the initial straight reference. For static layouts, `eis_rollout.json` uses the recorded trajectory. Moving objects receive only the initial EIS diagnostic. Visibility uses planar rays against other inserted objects. Use `--min-eis` to require a minimum pre-drive score. The default of zero leaves this metric diagnostic. Use `--goal scene` to review fidelity to the prompt, or `--goal passage` to require route completion, zero sampled collisions and the requested clearance.

## Directions and motion

The catalog states the facing **after conversion at placement yaw zero**. A positive heading turns from layout +Z toward −X. [Heading conversion](../agents/heading.py) adds the signed axis offset to the placement yaw. A van with `front_-X` points forward at yaw −π/2. A bench with `seat_-Z` faces forward at yaw π. The footprint uses the placement yaw alone. SCLO rejects directional relations on objects without a calibrated direction. Inspect `heading_rad` and `shift_m` in `sclo.json`. An optional plan-level `max_shift_m` bounds each center's displacement from its proposal.

In a [layout decision](../examples/moving_van_lane_review.json), give `heading_deg` in the initial ego frame. Forward is 0°, left +90°, right −90° and oncoming 180°. The planner subtracts the model's axis offset to get placement yaw. Saved decisions can still provide raw `yaw` in radians. Use one field at a time. SCLO holds explicit headings and constant travel fixed throughout optimization. For static objects with raw yaw, an explicit forward rule sets the heading. Only the source of a relative direction rule may turn. Conflicting directions require a new proposal.

For a moving group, set `motion` to `constant` or `waypoints` in the [Manager plan](../examples/moving_van_plan.json). Use a calibrated front or travel axis. Include the corresponding object-level motion in the Layout response. Omit both fields for static objects. In `map.png`, the dark triangle shows the calibrated facing and the blue line shows the requested path.

```json
{"type":"constant","speed_mps":1.0,"duration_s":4.0}
```

```json
{"type":"waypoints","speed_mps":1.5,"waypoints":[[1,20],[0.6,24],[0,28]]}
```

Waypoints use [X, Z] in the same initial ego frame as the placement. Begin near the starting proposal and omit heading and yaw. The [controller](../sim/motion.py) determines the first pose from its lookahead and the simulator time step. SCLO translates the whole path with its start, preserving the initial tangent. Plans with motion default to a 0.5 m displacement bound. At each step the renderer updates both the splats and collision box. Render previews the initial pose. Drive writes the forecast and measured travel, first stationary sample and maximum heading error to `motion.json`. The checker compares each actor pose with the controller and checks nose direction against observed displacement, including the first step.

Live Manager and Editor calls each have up to three validation attempts. Inspect `role_attempts.json` for rejection feedback and usage. The Layout Agent shares the bounded placement and review budget set by `--turns`. An invalid response cannot silently change the scene or select a different asset.

## Scope and licenses

See [third-party credits](THIRD_PARTY.md) including the nuPlan tracker, VAD and Waymo. The [MIT license](../LICENSE) applies to original LATTE software. HUGSIM-derived simulator code retains [its MIT notice](../licenses/HUGSIM.txt). The UniAD adapter retains the [UniAD Apache 2.0 notice](../licenses/UniAD.txt). The adapters change scene loading, frame transforms, checkpoint paths, process isolation and rollout reporting.

Bundled PLYs, example renders, dataset assets, branding, reference images, simulator scenes, external packages and model weights are outside the LATTE software license. Consult the source terms for each. The [dataset guide](https://huggingface.co/datasets/Zaiyi/LATTE-SAM3D-600/blob/main/resources/SAM3D_600/README.md) describes the reconstruction sources and processing.
