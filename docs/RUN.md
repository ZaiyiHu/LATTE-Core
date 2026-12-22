# Reproduce a Waymo drive on Linux

For the [CPU demo](../README.md#quick-start), jump to [environment commands](#8-cpu-environment-and-tests). For Linux, start a fresh Bash shell in the repository root on a filesystem that supports named pipes. Use a new `--out` directory for each run.

| Goal | Hardware | Python |
| --- | --- | --- |
| Render a preview | One NVIDIA GPU | 3.11.10 for simulation |
| Run a closed-loop drive | Two NVIDIA GPUs | Add 3.9.23 for UniAD or VAD |

For a preview, skip the Python 3.9 environment, policy commands, policy checkout and weights. Use physical GPU IDs from `nvidia-smi`. Keep this shell open.

```bash
export SIM_GPU=0 POLICY_GPU=1
export LATTE_POLICY_TIMEOUT=600
export PYTHONNOUSERSITE=1
unset PYTHONPATH LATTE_VAD_PYTHON
export OMP_NUM_THREADS=1
nvidia-smi
python3.11 -m venv --copies .venv-sim
python3.9 -m venv --copies .venv-policy
source .venv-sim/bin/activate
export LATTE_UNIAD_PYTHON="$PWD/.venv-policy/bin/python"
```

Keep the two environments separate and omit `--system-site-packages`. To resume, repeat the exports and `source` command. Both policies use `LATTE_UNIAD_PYTHON`. For a separate VAD environment, set `LATTE_VAD_PYTHON` to its absolute interpreter path. Without an explicit interpreter, the adapter activates the Conda environment named after the policy.

## 1. Install the two environments

Install Git, the CUDA 11.8 toolkit, a compatible NVIDIA driver and a C++ compiler. Check `nvcc --version`. If needed, set `CUDA_HOME` and add its `bin` directory to `PATH`.

These settings target RTX 3090 GPUs. For other cards, adjust both architecture values or omit the first line for automatic detection.

```bash
export TORCH_CUDA_ARCH_LIST=8.6 TCNN_CUDA_ARCHITECTURES=86
export MAX_JOBS=4
bash scripts/setup_linux.sh sim
bash scripts/setup_linux.sh policy
```

The [installer](../scripts/setup_linux.sh) installs [simulator](../requirements-gpu.txt) and [policy](../requirements-policy.txt) dependencies and builds CUDA extensions without build isolation. Reduce `MAX_JOBS` if the compiler runs out of memory.

By default, the script checks out the following revisions and their submodules under `.cuda-sources/`. To skip Git, set `LATTE_CUDA_SOURCES` to an absolute directory containing the complete source trees below.

| Folder | Upstream revision |
| --- | --- |
| `splat` | [HUGSIM_splat](https://github.com/hyzhou404/HUGSIM_splat/tree/88f2a40c4e2f6bafde2beeaba6c43bbb0ccb1f5f) with GLM |
| `tiny` | [tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn/tree/2e757bbe781db59c4980d389d7dccbf5edc09669) with CUTLASS, fmt and cmrc |
| `mmcv` | [MMCV](https://github.com/open-mmlab/mmcv/tree/f4167fe1e3d106cd641708d269ddbff568393437) with CUDA ops enabled by the installer |

### Check both installations

```bash
python -m pip check
"$LATTE_UNIAD_PYTHON" -m pip check
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -c 'import torch, tinycudann, roma, inspect; from gsplat.rendering import rasterization; assert torch.cuda.is_available() and "smts" in inspect.signature(rasterization).parameters'
python -m scripts.offline_astra_check --out outputs/sdk
```

Expect `toy_pass`. If the renderer check fails, verify the tiny-cuda-nn architecture and use the HUGSIM fork of gsplat for semantic channels.

## 2. Prepare scene, policy and assets

**Scene.** Extract [113792265837_0_200.zip](https://huggingface.co/datasets/XDimLab/HUGSIM/blob/main/scenes/waymo/113792265837_0_200.zip) from the [HUGSIM dataset](https://huggingface.co/datasets/XDimLab/HUGSIM) under `resources/HUGSIM_data/scenes/`. Keep a single scene directory as shown below. If the Hub preview fails, open the file listing.

**Policy.** Install only the policy you plan to run. Use authorized data and trusted checkpoints and plugins. For UniAD, keep the complete [UniAD_SIM checkout](https://github.com/hyzhou404/UniAD_SIM/tree/5fb279e39912a5ac7f58e00d56b065cadcd0a749) including `projects/` and `data_temp/`. Add the [stage 2 E2E checkpoint](https://github.com/OpenDriveLab/UniAD/releases/download/v1.0.1/uniad_base_e2e.pth). You can symlink the scene and policy directories.

```text
resources/HUGSIM_data/scenes/113792265837_0_200/
  cfg.yaml
  ground_param.pkl
  scene.pth
external/UniAD_SIM-main/
  projects/configs/stage2_e2e/base_e2e.py
  projects/mmdet3d_plugin/
  data_temp/others/motion_anchor_infos_mode6.pkl
  ckpts/uniad_base_e2e.pth
```

For VAD, keep the same scene and policy environment. Use the complete [VAD_SIM](https://github.com/hyzhou404/VAD_SIM/tree/0c749670c4b0883d3cf5763ee3917703c33d9aa4) checkout and the [VAD-Base checkpoint](https://drive.google.com/file/d/1FLX-4LVm4z-RskghFbxGuYlcYOQmV5bS/view?usp=sharing) from the [VAD model zoo](https://github.com/hustvl/VAD#model-zoo). Name the file `VAD_base.pth`.

```text
external/VAD_SIM-main/
  projects/configs/VAD/VAD_base_e2e.py
  projects/mmdet3d_plugin/
  tools/closeloop/dataparser.py
  ckpts/VAD_base.pth
```

Check the scene and run only the `--check` line for your installed policy. This verifies CUDA, imports, configuration and required files. The drive loads the weights. UniAD looks for anchors in `data/others/`, then `data_temp/others/`.

```bash
scene=resources/HUGSIM_data/scenes/113792265837_0_200
for f in cfg.yaml ground_param.pkl scene.pth; do test -s "$scene/$f" || { echo "Missing $f"; exit 1; }; done
bash sim/policy.sh "$POLICY_GPU" --check uniad  # for UniAD
bash sim/policy.sh "$POLICY_GPU" --check vad    # for VAD
```

### Choose a Waymo road

Use `--scene` for the edit and `--waymo-scene` for the road. In `scripts.reproduce`, `agents.autoplan` and `sim.run`, the default road is `113792265837_0_200`. Pick one of [22 starting poses](../examples/scenarios/waymo/easy-00.json) (X, Z, yaw in degrees, initial speed 1 m/s and zero steering) or supply a scenario YAML. Install the corresponding reconstruction.

For a 70° start at (33, 20), place `cfg.yaml`, `ground_param.pkl` and `scene.pth` in `resources/HUGSIM_data/scenes/881121006469_0_200/`.

```bash
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m scripts.reproduce --scene moving_van \
  --waymo-scene 881121006469 --drive --ad-cuda "$POLICY_GPU" --out outputs/van-8811
```

* `881121006469` and `881121006469_0_200` select the same road. Use `--hugsim-root /path/to/HUGSIM_data` for an existing data tree.
* A local `scenarios/waymo/scene-<id>-easy-00.yaml` overrides the bundled pose. Unknown IDs need a scenario file.
* To pass `--waymo-scene path/to/scenario.yaml`, adapt the [example YAML](../examples/scenarios/waymo/scene-113792265837-easy-00.yaml). Set `scene_name`, `start_ab`, `start_euler` (yaw only), `start_velo` and `start_steer` for that road. Leave `plan_list` empty for LATTE actors.

`waymo.json` saves the start beside `history.json` for retries and replay. Replay uses this start unless you select another road. Layouts, waypoints, BEV and rollouts share an initial frame with the ego at (0, 10) facing +Z. Preview saved layouts on each new road.

## 3. Replay the bundled examples

The installer verifies the three bundled PLYs under `examples/assets/<category>/<id>/splat.ply`. Each replay converts them under its own `--out` directory.

```bash
python -m scripts.install_sam3d_bank --verify-only
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m scripts.reproduce --scene roadside --out outputs/roadside-preview
```

Look for `Selected 3 of 3 assets.` and `render_approved`. Open `outputs/roadside-preview/after.png` for the front view. This preset masks the rear cameras in the mosaic. For full drives, run the following UniAD examples or add `--policy vad` for VAD.

```bash
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m scripts.reproduce --scene corridor --drive --ad-cuda "$POLICY_GPU" --out outputs/drive-corridor
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m scripts.reproduce --scene roadside --drive --ad-cuda "$POLICY_GPU" --out outputs/drive-roadside
```

Check `run/history.json` and `run/turn-01/drive/rollout.json`. The corridor test prints `Crossed all eight gates.` and saves `crossings.json`. It interpolates the ego center between poses at each cone pair. The simulator separately checks footprint collisions and clearance.

### Evaluate a van scene

Choose UniAD or VAD. Saved agent responses define the layout. SCLO, rendering, policy inference and iLQR run locally with the bundled assets.

```bash
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m scripts.reproduce --scene moving_van \
  --drive --policy uniad --ad-cuda "$POLICY_GPU" --out outputs/moving-uniad
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m scripts.reproduce --scene moving_van \
  --drive --policy vad --ad-cuda "$POLICY_GPU" --out outputs/moving-vad
```

The [moving proposal](../examples/moving_van_lane_review.json) asks the van to drive at 1 m/s for four seconds, then stop. Check that the rear doors face the camera. To park on the right, change `moving_van` to `van`. The [parked plan](../examples/van_plan.json) limits center adjustment to 0.35 m. Omit `--drive` for a one-GPU preview.

* **Scene.** Open `after.png` and `run/turn-01/drive/video.mp4`. In the turn folder, `scene_check.json` checks heading, position and motion. Early termination can leave `stop_observed` false.
* **Outcome.** The van and GPU AutoPlan default to `--goal scene`. A terminal event, including collision or deviation, yields `scene_evaluated`. A step limit is incomplete. The bundled van runs once. [Live review](#how-the-loop-works) can revise a scene that misses the prompt.
* **Passage.** `drive/rollout.json` records ego and actor poses. `recheck.json` tests clearance separately. Use `--goal passage` for a clear route, as in the CPU, recovery, corridor and roadside examples. Replanning in replay needs another saved decision.

### Read the synchronized views

Open `run/baseline/semantic.png`. Purple marks roads, pink sidewalks and black unknown areas. Red points show vehicle Gaussians from the reconstruction. Their XYZ centers are in `run/baseline/view/native_vehicles.npy`.

Play these videos together from the start.

| File in the turn folder | Contents |
| --- | --- |
| `drive/video.mp4` | Camera mosaic sent to the driving policy, with the front view at top center |
| `drive/bev2d_simulation.mp4` | A 40 m square following the ego with the initial +Z direction up. Blue marks the ego, orange marks motion-controlled objects and green marks static insertions. Red points stay fixed in the scene. |

Both use pre-action poses at 4 Hz. Frame 0 shows the initial pose and `placements.json`. Frame `i > 0` uses `trajectory[i-1]` from `drive/rollout.json`. The last action has no subsequent frame.

For a separate front-camera edit, follow [Bonus · Video refinement](../bonus/README.md).

### Run the three-agent SCLO example

Follow [the four-cone walkthrough](METHODS.md#run-sclo-in-hugsim) to replay the Manager and Editor, optimize poses and drive the result. The corridor and roadside presets keep their fixed poses.

## 4. Test collision recovery

Install the bundled assets into `resources/SAM3D_ASSETS/`. The installer verifies existing conversions against their receipts. For changed files or a missing receipt, choose a fresh `--target` and pass the matching `--asset-root` to AutoPlan.

```bash
python -m scripts.install_sam3d_bank
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m scripts.offline_astra_check --engine drive --ad-cuda "$POLICY_GPU" --out outputs/recovery
```

The first drive intentionally collides. Expect `replan_required`, then `drive_pass` if the revised layout succeeds. A local SDK mock supplies six agent replies for eight cones. Each attempt runs SCLO, rendering, UniAD and iLQR from the same starting pose.

## 5. Inspect the result

* **Decisions.** Open `outputs/recovery/history.json` and `sdk-mock-trace.json`. Compare `turn-01/drive/rollout.json` with `turn-03/drive/rollout.json` for the revised trajectory.
* **Passage.** The ego must reach the final reference index without sampled collisions. The default foreground clearance is 0.5 m, checked at logged poses and ten substeps per interval. Foreground checks use oriented rectangles and background checks use scene points.
* **Incomplete runs.** A short `--max-steps` run may end early. A stopped or exhausted AutoPlan run exits with code 2. Check `turn-*/drive/output.txt`, `turn-*/policy.log`, GPU availability and the policy interpreter. `LATTE_POLICY_TIMEOUT` allows 600 seconds per FIFO exchange here, up from the 180-second default.
* **Data.** Keep logs, images and trajectories local. Read the [model instructions](#7-choose-a-vision-language-model) before using a remote endpoint.

## 6. Optional full bank

The [full archive](https://huggingface.co/datasets/Zaiyi/LATTE-SAM3D-600) is private and requires Hugging Face dataset access. The three bundled assets work independently of this bank.

The [shortlist](https://huggingface.co/datasets/Zaiyi/LATTE-SAM3D-600/blob/main/resources/SAM3D_600/curated.csv) spans 21 categories across the 600-object collection. See the [data guide](https://huggingface.co/datasets/Zaiyi/LATTE-SAM3D-600/blob/main/resources/SAM3D_600/README.md) for scale, orientation and selection criteria.

Install the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) and run `hf auth login` with an authorized account. Convert upgrades into a new directory to apply the latest calibration.

### Download the 96 selected objects

Allow about 2.20 GB for PLYs and 10.20 GB for converted assets. The installer checks catalog hashes.

```bash
repo=Zaiyi/LATTE-SAM3D-600
bank=resources/SAM3D_600
hf download "$repo" "$bank/catalog.json" "$bank/curated_paths.txt" --repo-type dataset --local-dir .
mapfile -t paths < "$bank/curated_paths.txt"
hf download "$repo" "${paths[@]}" --repo-type dataset --local-dir .
python -m scripts.install_sam3d_bank --bank "$bank" --verify-only
python -m scripts.install_sam3d_bank --bank "$bank" --target resources/SAM3D_CURATED
```

Expect `Selected 96 of 600 assets.` Use `--asset-root resources/SAM3D_CURATED` with `agents.autoplan`.

### Inspect the complete archive

```bash
hf download Zaiyi/LATTE-SAM3D-600 --repo-type dataset \
  --include "resources/SAM3D_600/*" --local-dir .
sha256sum -c resources/SAM3D_600/SHA256SUMS.txt
python -m scripts.install_sam3d_bank --bank resources/SAM3D_600 --selection original --dry-run
python -m scripts.install_sam3d_bank --bank resources/SAM3D_600 --include-rejected --dry-run
```

The full download takes about 13.69 GB. The original paper filter selects 405 objects in 54 categories. The 96-object shortlist is a later selection. `--include-rejected` selects all 600. Replace `--dry-run` with `--target` and a fresh directory to convert them (46.4 GB or 63.6 GB respectively). `--ids` overrides the shortlist. IDs outside the original filter also need `--include-rejected`.

### Replay a work zone from the shortlist

The 96-object set adds reflective drums and a safety fence for this replay.

```bash
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m agents.autoplan --backend replay \
  --engine drive --goal passage --ad-cuda "$POLICY_GPU" --asset-root resources/SAM3D_CURATED \
  --responses examples/workzone_review.json --out outputs/workzone \
  --prompt "Protect a parked van with drums and a safety fence."
```

For a smaller installation, download just the catalog and three PLYs.

```bash
bank=resources/SAM3D_600
hf download Zaiyi/LATTE-SAM3D-600 "$bank/catalog.json" \
  "$bank/barrel/barrel_0001/splat.ply" \
  "$bank/road_work_barrier_fence/road_work_barrier_fence_0007/splat.ply" \
  "$bank/delivery_van/delivery_van_0000/splat.ply" --repo-type dataset --local-dir .
python -m scripts.install_sam3d_bank --bank "$bank" --target resources/SAM3D_WORKZONE \
  --ids barrel_0001 road_work_barrier_fence_0007 delivery_van_0000
```

Rerun the replay command with `--asset-root resources/SAM3D_WORKZONE` and a fresh `--out`. Expect `drive_pass` and check `turn-01/drive/rollout.json`.

## 7. Choose a vision-language model

Both backends run the three agents, calibrate poses and review drives. In the simulator shell, run `python -m scripts.install_sam3d_bank` once. Use an endpoint authorized to receive your prompts and scene images. For offline adapter tests, see [CPU checks](#8-cpu-environment-and-tests).

### Qwen3-VL-32B

The [Qwen adapter](../agents/qwen_api.py) connects to an OpenAI-compatible Chat Completions server. Use an existing endpoint or run [vLLM and Qwen3-VL-32B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct) in a separate GPU environment. Allow at least five images per request for review.

```bash
vllm serve Qwen/Qwen3-VL-32B-Instruct --host 127.0.0.1 --port 8000 \
  --limit-mm-per-prompt '{"image":5}'
```

In the simulator shell, set the API root and exact served model name. Leave `QWEN_VL_API_KEY` empty for an unauthenticated local server or set it privately for a protected endpoint.

```bash
export QWEN_VL_BASE_URL=http://127.0.0.1:8000/v1
export QWEN_VL_MODEL=Qwen/Qwen3-VL-32B-Instruct
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m agents.autoplan --backend qwen --engine drive \
  --ad-cuda "$POLICY_GPU" --turns 8 --out outputs/qwen-van \
  --prompt "A delivery van ahead drives forward four metres, then stops in the lane."
```

Defaults are `VLM_TIMEOUT_SEC=3600`, `VLM_MAX_TOKENS=4096` and temperature 0.2. Check `history.json` for the backend, model and decisions.

### Astra

Enter an authorized key privately. The client checks `ASTRA_API_KEY` first, then `OPENAI_API_KEY`.

```bash
read -rsp "Astra API key " ASTRA_API_KEY
echo
export ASTRA_API_KEY
export ASTRA_MODEL=gpt-6.3-astra
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m agents.autoplan --backend astra --engine drive \
  --ad-cuda "$POLICY_GPU" --turns 8 --min-clearance 0.5 --out outputs/live \
  --prompt "A delivery van ahead drives forward four metres, then stops in the lane."
unset ASTRA_API_KEY
```

The OpenAI Responses API can receive prompts, asset IDs and dimensions, road estimates, camera images, maps, sampled trajectories and feedback. Requests use `store=False` and may incur charges. Limit shared objects with `--asset-root`. Keep prompts and IDs free of sensitive data. Exclude credentials and local outputs from Git.

### How the loop works

1. [AutoPlan](../agents/autoplan.py) sends the empty scene and request through the [Qwen adapter](../agents/qwen_api.py) or [Astra adapter](../agents/astra_api.py).
2. [Scene trials](../agents/scene_trials.py) check asset keys, parameters, overlap and the starting ego pose. Scaling happens in the trial directory.
3. [The renderer](../sim/renderer.py) previews the layout. The Layout Agent reviews headings, motion, dimensions and camera views. It can adjust the scene, accept or stop.
4. [The simulator](../sim/run.py) runs UniAD or VAD with iLQR. In `--goal passage` mode, collisions, deviations, low clearance or step limits can trigger a retry.
5. In `--goal scene` mode, [visual review](../agents/visual_review.py) compares the prompt with frames, map, forecast and observed motion. A `revise` verdict can trigger a new drive within `--turns`. Truncated actions may receive `partial`. A collision alone requires no edit. Check `scene_review.json` and `motion.json`.

For moving assets and models without facing labels, the reviewer checks [four labeled views](../sim/profiles.py). The right-facing and camera-facing views must agree with each other and any known axis. Moving assets need confidence of at least 0.8. Three rejected readings stop planning. Inspect `profiles/` and `profiles.json`. The plan ties each result to its checkpoint and dimensions.

This offline check uses the shared bank. Scripted replies first disagree on orientation, then correct it. After a two-metre drive, the reviewer asks for the full four metres and a stop.

```bash
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m scripts.offline_astra_check --engine drive \
  --motion-review --ad-cuda "$POLICY_GPU" --out outputs/motion-review
```

Each proposal replaces the entire object list. Use metres, X right, Z forward and yaw in radians. See [directions and motion](METHODS.md#directions-and-motion) for headings. Dimensions are local X span, Z span and height. Scale is relative to the calibrated asset. Positive `lift_m` raises it. See the [van](../examples/van_review.json), [bench](../examples/bench_review.json) and [collision recovery](../examples/cones_recovery.json) examples.

For `--backend replay`, pass a previous `history.json` as `--responses`. Keep the same prompt, bank, policy and engine. Replay restores decisions and reruns optimization, simulation and pose checks. A `"source":"replay"` verdict belongs to the original run. Check the new trajectory separately.

## 8. CPU environment and tests

Start a fresh shell at the repository root with Python 3.11 or 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python -m scripts.install_sam3d_bank --verify-only
python -m agents.autoplan --out outputs/demo
python -m pytest -q tests
```

On Windows, create the environment with `python -m venv .venv` and run `.\.venv\Scripts\Activate.ps1` in PowerShell. The offline demo moves a van blocking the route. Expect `replan_required`, then `toy_pass`. Inspect `outputs/demo/history.json` and both `turn-*/map.png` files. For tests requiring PyTorch and plyfile, see [SCLO on CPU](METHODS.md#run-sclo-on-cpu).

The optional checks below run EIS and test both SDKs with local HTTP mocks.

```bash
python -m scripts.debug_eis_demo
python -m pip install openai==2.7.1
python -m scripts.offline_astra_check --out outputs/cpu-sdk
python -m scripts.offline_astra_check --backend qwen --out outputs/cpu-sdk-qwen
```

## 9. Sources

The simulator adapts [HUGSIM](https://github.com/hyzhou404/HUGSIM/tree/62c690d39fd90020e68a196bd8bcc1c4d4191f2e) under its [MIT notice](../licenses/HUGSIM.txt). See [software and data notices](THIRD_PARTY.md) for nuPlan, UniAD, VAD, Waymo and the example reconstructions.
