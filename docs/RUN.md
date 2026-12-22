# Reproduce a Waymo drive on Linux

Use Bash at the repository root. For the [CPU demo](../README.md#quick-start), see the [environment commands](#8-cpu-environment-and-tests). Start a fresh shell for this guide. Use a local filesystem with named pipes. Use one NVIDIA GPU for rendering or two for a full drive, with compatible drivers. For preview only, skip all Python 3.9 and policy commands, including the policy checkout and checkpoint. The reference setup uses CUDA 11.8, Python 3.11.10 for rendering and Python 3.9.23 for UniAD and VAD. Use the physical device IDs reported by `nvidia-smi` and keep the same shell throughout.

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

Substitute the paths to your base Python interpreters if needed. Never use `--system-site-packages`. For a full drive, keep both environments separate. When returning to an existing installation, activate the simulator and export the same variables again. Both adapters use `LATTE_UNIAD_PYTHON`. To use a separate VAD interpreter, export its absolute path as `LATTE_VAD_PYTHON`. Without an explicit interpreter the fallback is a Conda environment named after the policy.

## 1. Install the two environments

Install the CUDA 11.8 development toolkit, a compatible host C++ compiler and Git. Check `nvcc --version`. Set `CUDA_HOME` and put its `bin` on `PATH` if needed. Ensure the machine has enough disk space for two PyTorch installations, the download cache and the builds. We used two RTX 3090s per drive. The following architecture settings are for those cards. For other GPUs set the matching compute capabilities or let the builds detect them.

```bash
export TORCH_CUDA_ARCH_LIST=8.6 TCNN_CUDA_ARCHITECTURES=86
export MAX_JOBS=4
bash scripts/setup_linux.sh sim
bash scripts/setup_linux.sh policy
```

The [installer](../scripts/setup_linux.sh) updates pip in each environment **before** resolving CUDA PyTorch wheels. It installs the separate [simulator](../requirements-gpu.txt) and [policy](../requirements-policy.txt) packages and builds the CUDA extensions. Keep build isolation off for these extensions. Reduce `MAX_JOBS` if the compiler runs out of memory.

By default the script checks out these revisions with their submodules in `.cuda-sources/`. To use local sources, put the three complete source trees in one directory, using the names below. Export `LATTE_CUDA_SOURCES` as the absolute path to that directory before running the installer. This skips Git operations. The test machine used the local-source route with fresh source archives and pinned submodules, and fetched Python packages from the network.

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

The SDK test should print `toy_pass`. If the renderer check fails, verify the HUGSIM fork of gsplat and the tiny-cuda-nn compute capability. A stock gsplat wheel with the same version can lack semantic channels.

## 2. Prepare scene, policy and assets

Use trusted inputs. The simulation reads Python checkpoints and pickles and executes the policy plugin. Keep them outside Git. Extract [113792265837_0_200.zip](https://huggingface.co/datasets/XDimLab/HUGSIM/blob/main/scenes/waymo/113792265837_0_200.zip) from the [HUGSIM dataset](https://huggingface.co/datasets/XDimLab/HUGSIM). The Hub preview may fail to parse the dataset. Use its file listing. Avoid an extra `waymo/` or duplicate scene directory. For UniAD, place the authorized reconstruction and the [UniAD_SIM checkout](https://github.com/hyzhou404/UniAD_SIM/tree/5fb279e39912a5ac7f58e00d56b065cadcd0a749) at the following paths, or symlink the corresponding directories. Use the [stage 2 E2E checkpoint](https://github.com/OpenDriveLab/UniAD/releases/download/v1.0.1/uniad_base_e2e.pth). Keep the complete `projects/` tree and the archive's `data_temp/` directory. No training dataset or policy source edits are required for this example.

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

For VAD, use the same scene and policy environment. Obtain [VAD_SIM](https://github.com/hyzhou404/VAD_SIM/tree/0c749670c4b0883d3cf5763ee3917703c33d9aa4) and the [VAD-Base checkpoint](https://drive.google.com/file/d/1FLX-4LVm4z-RskghFbxGuYlcYOQmV5bS/view?usp=sharing) listed in the [VAD model zoo](https://github.com/hustvl/VAD#model-zoo). Keep the checkout intact and save the model with this exact filename. Each policy only needs its own checkout and weights.

```text
external/VAD_SIM-main/
  projects/configs/VAD/VAD_base_e2e.py
  projects/mmdet3d_plugin/
  tools/closeloop/dataparser.py
  ckpts/VAD_base.pth
```

Run the check for each installed policy. The inference process handles the NetworkX 2.2 import on Python 3.9 and the legacy VAD box operator name. No changes to installed packages are needed. The adapter looks in `data/others/` first and falls back to `data_temp/others/`. It resolves the two Dice registration conflicts inside the policy process. The preflight checks imports, plugin registration, configuration, anchor and checkpoint presence and CUDA visibility. Actual weight loading happens during the drive.

```bash
scene=resources/HUGSIM_data/scenes/113792265837_0_200
for f in cfg.yaml ground_param.pkl scene.pth; do test -s "$scene/$f" || { echo "Missing $f"; exit 1; }; done
bash sim/policy.sh "$POLICY_GPU" --check uniad  # for UniAD
bash sim/policy.sh "$POLICY_GPU" --check vad    # for VAD
```

### Choose a Waymo road

`--scene` selects the edit (for example `moving_van`). `--waymo-scene` selects the road for `scripts.reproduce`, `agents.autoplan` and `sim.run`. The default is `113792265837_0_200`. Choose an ID from [22 starting poses](../examples/scenarios/waymo/easy-00.json). Each row gives X, Z and yaw in degrees, with initial speed 1 m/s and steering 0. Install only the reconstructions you want to use.

For example, place `cfg.yaml`, `ground_param.pkl` and `scene.pth` in `resources/HUGSIM_data/scenes/881121006469_0_200/`. This road starts at (33, 20) with a 70° heading.

```bash
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m scripts.reproduce --scene moving_van \
  --waymo-scene 881121006469 --drive --ad-cuda "$POLICY_GPU" --out outputs/van-8811
```

The short ID and `881121006469_0_200` select the same reconstruction. To use an existing data tree, pass `--hugsim-root /path/to/HUGSIM_data`. An installed `scenarios/waymo/scene-<id>-easy-00.yaml` takes precedence over the bundled pose. You can also pass `--waymo-scene path/to/scenario.yaml` directly. Start from the [example YAML](../examples/scenarios/waymo/scene-113792265837-easy-00.yaml) and use the reconstruction's own `scene_name`, `start_ab`, `start_euler` (planar yaw only), `start_velo` and `start_steer`. Leave `plan_list` empty so LATTE supplies the actors. An unknown ID needs a matching scenario file.

The selected start is saved in `waymo.json` alongside `history.json` and reused for every preview, drive and retry. An AutoPlan history replay uses the recorded start unless you explicitly choose another road. The saved layout, BEV, waypoints and rollout all use the same initial frame. The ego starts at (0, 10) facing +Z. The renderer maps each object back into the reconstruction, and the policy sees the native camera poses. A saved layout can land outside the drivable area on a different road. Inspect the preview or create a new layout for that road.

## 3. Replay the bundled examples

The three PLY files live under `examples/assets/<category>/<id>/splat.ply`. The simulator reads a converted copy of each asset. The following commands create the copies under their own `--out` directories. Leave these directories empty by choosing unused names. All commands run from the extracted repository root.

```bash
python -m scripts.install_sam3d_bank --verify-only
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m scripts.reproduce --scene roadside --out outputs/roadside-preview
```

Expect `Selected 3 of 3 assets.`, successful verification and `render_approved`. Open `outputs/roadside-preview/after.png` for the front camera. The raw mosaic masks the rear cameras in this Waymo preset. For the full drives, use the commands below.

```bash
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m scripts.reproduce --scene corridor --drive --ad-cuda "$POLICY_GPU" --out outputs/drive-corridor
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m scripts.reproduce --scene roadside --drive --ad-cuda "$POLICY_GPU" --out outputs/drive-roadside
```

Each command should exit successfully. Verify `run/history.json` and `run/turn-01/drive/rollout.json` in each output directory. The corridor check linearly interpolates the ego X coordinate between adjacent recorded poses at every cone pair's Z. It checks the vehicle center crossed from behind each gate to the space between its markers. The simulator separately tests the vehicle footprint for collisions and clearance. The expected corridor output includes `Crossed all eight gates.` and `crossings.json`. GPU execution can vary across machines.

### Evaluate a van scene

Choose one command, or run both. Use a new output name on every run. The saved Manager, Scene Editor and Layout responses define the scene. SCLO, the renderer, the driving policy and iLQR run locally. No Astra key or full asset bank is required.

```bash
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m scripts.reproduce --scene moving_van \
  --drive --policy uniad --ad-cuda "$POLICY_GPU" --out outputs/moving-uniad
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m scripts.reproduce --scene moving_van \
  --drive --policy vad --ad-cuda "$POLICY_GPU" --out outputs/moving-vad
```

For a parked vehicle on the right, change `moving_van` to `van` and choose a new `--out`. Omit `--drive` to preview on one GPU. The [parked plan](../examples/van_plan.json) limits the center adjustment to 0.35 m. The [moving proposal](../examples/moving_van_lane_review.json) requests 1 m/s for four seconds, then a stop. In the front view, the rear doors should face the camera.

* Open `after.png` and `run/turn-01/drive/video.mp4`. Inspect `run/turn-01/scene_check.json` for heading, start position and observed travel. The check compares every available actor pose with the requested motion. If the policy terminates early, `stop_observed` may be false.
* The van examples and GPU AutoPlan default to `--goal scene`. The bundled van replay runs once. `scene_evaluated` records a terminal event, including collision or route deviation. A step limit is incomplete. [Live review](#how-the-loop-works) can request another placement if the scene misses the prompt.
* `drive/rollout.json` stores the policy trajectory and per-step actors. `recheck.json` reports a separate passage test. Its `passed` field can be false for a correctly constructed hazard. To require a clear route, choose `--goal passage`. The CPU demo, recovery test and original corridor and roadside presets use passage mode. A replay can only replan when another decision is supplied.

### Read the synchronized views

Open `run/baseline/semantic.png` for the initial map. Purple is road, pink is sidewalk and black is unknown. Red points mark vehicle-class Gaussians already present in the reconstruction. They can be sparse or absent in the current view. The separate `run/baseline/view/native_vehicles.npy` contains their XYZ centers in the layout frame.

Each driven turn writes two videos. Play them from the start at the same speed.

| File in the turn folder | Contents |
| --- | --- |
| `drive/video.mp4` | Camera mosaic sent to the driving policy, with the front view at top center |
| `drive/bev2d_simulation.mp4` | A 40 m square following the ego with the initial +Z direction up. Blue marks the ego, orange marks motion-controlled objects and green marks static insertions. Red points stay fixed in the scene. |

Both videos use the pre-action state at 4 Hz. Frame zero shows the starting pose and `placements.json`. Frame `i` for `i > 0` uses `drive/rollout.json` entry `trajectory[i-1]`. The last recorded action has no subsequent camera frame.

### Run the three-agent SCLO example

Follow [the four-cone walkthrough](METHODS.md#run-sclo-in-hugsim) to execute the Manager and Editor transcript, optimize the initial poses and drive the refined layout. Use the same shell and GPU settings. The two fixed presets above preserve their original poses.

## 4. Test collision recovery

This optional test uses the original eight-cone recovery example. Install the bundled objects once into `resources/SAM3D_ASSETS/` for commands that use the shared bank. The installer reuses objects after checking the source, calibration, checkpoint and dimensions against a conversion receipt. A missing receipt or changed file requires a fresh `--target` and the corresponding `--asset-root`. Existing files are preserved.

```bash
python -m scripts.install_sam3d_bank
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m scripts.offline_astra_check --engine drive --ad-cuda "$POLICY_GPU" --out outputs/recovery
```

Expect a deliberate first collision, `replan_required` and finally `drive_pass` if the revised eight-cone layout passes. The real Responses SDK receives six scripted replies via a local HTTP mock. The Manager and Scene Editor bind eight cones. The Layout Agent proposes and accepts two layouts, each refined by SCLO. No API key or live model is used. The test checks collision feedback and runs actual rendering, UniAD inference and iLQR control on both drives. The second drive starts again from the initial pose. Live model results can differ.

## 5. Inspect the result

* Open `outputs/recovery/history.json` and `sdk-mock-trace.json` for decisions and feedback. Check `turn-01/drive/rollout.json` for the failure and `turn-03/drive/rollout.json` for the revised trajectory. The MP4 shows pre-action frames. The trace records post-action poses.
* Passage mode requires the final reference index, zero sampled collisions and a minimum foreground clearance of 0.5 m across the logged poses and ten substeps per interval. Foreground checks use oriented rectangles and background checks use scene points. These simulation checks do not establish real-world safety.
* A short `--max-steps` test is incomplete. A stopped or exhausted AutoPlan run exits with code 2. If the policy exits, read `turn-*/drive/output.txt` and `turn-*/policy.log` locally. Check GPU availability and the policy interpreter. The guide allows 600 seconds per FIFO exchange for cold starts. The code defaults to 180 seconds when `LATTE_POLICY_TIMEOUT` is unset.
* Keep logs, camera images and trajectories private. For online inference, read the [model instructions](#7-choose-a-vision-language-model) before sending any images.


## 6. Optional full bank

The [full archive](https://huggingface.co/datasets/Zaiyi/LATTE-SAM3D-600) retains all 600 reconstructions. The [shortlist](https://huggingface.co/datasets/Zaiyi/LATTE-SAM3D-600/blob/main/resources/SAM3D_600/curated.csv) covers 21 categories. See the [data guide](https://huggingface.co/datasets/Zaiyi/LATTE-SAM3D-600/blob/main/resources/SAM3D_600/README.md) for orientation, scale and screening notes.

Use Bash from the LATTE Core root with the simulator environment active and the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) installed. Run `hf auth login` if access requires authentication. Use a fresh output directory when upgrading. Previously converted checkpoints retain their original rotations and origins.

### Download the 96 selected objects

The selected PLYs require about 2.20 GB. Conversion adds 10.20 GB. The installer checks each selected PLY against its catalog hash.

```bash
repo=Zaiyi/LATTE-SAM3D-600
bank=resources/SAM3D_600
hf download "$repo" "$bank/catalog.json" "$bank/curated_paths.txt" --repo-type dataset --local-dir .
mapfile -t paths < "$bank/curated_paths.txt"
hf download "$repo" "${paths[@]}" --repo-type dataset --local-dir .
python -m scripts.install_sam3d_bank --bank "$bank" --verify-only
python -m scripts.install_sam3d_bank --bank "$bank" --target resources/SAM3D_CURATED
```

Expect `Selected 96 of 600 assets.` Pass `--asset-root resources/SAM3D_CURATED` to `agents.autoplan`. The two bundled drives work without this download.

### Inspect the complete archive

```bash
hf download Zaiyi/LATTE-SAM3D-600 --repo-type dataset \
  --include "resources/SAM3D_600/*" --local-dir .
sha256sum -c resources/SAM3D_600/SHA256SUMS.txt
python -m scripts.install_sam3d_bank --bank resources/SAM3D_600 --selection original --dry-run
python -m scripts.install_sam3d_bank --bank resources/SAM3D_600 --include-rejected --dry-run
```

The complete download takes about 13.69 GB. The historical filter selects 405 objects across 54 categories. `--include-rejected` selects all 600 for inspection. Replace `--dry-run` with `--target` and a fresh directory to convert either set. Allow about 46.4 GB or 63.6 GB respectively for converted data. Explicit `--ids` overrides the shortlist. IDs outside the historical filter also need `--include-rejected`.

### Replay a work zone from the shortlist

After the 96-object installation, run the following command in the same shell as the bundled drives. It uses an additional reflective drum and a safety fence from the dataset.

```bash
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m agents.autoplan --backend replay \
  --engine drive --goal passage --ad-cuda "$POLICY_GPU" --asset-root resources/SAM3D_CURATED \
  --responses examples/workzone_review.json --out outputs/workzone \
  --prompt "Protect a parked van with drums and a safety fence."
```

For a smaller installation, download only the catalog and the three PLYs listed below. Stay in the repository root and choose unused target and output names.

```bash
bank=resources/SAM3D_600
hf download Zaiyi/LATTE-SAM3D-600 "$bank/catalog.json" \
  "$bank/barrel/barrel_0001/splat.ply" \
  "$bank/road_work_barrier_fence/road_work_barrier_fence_0007/splat.ply" \
  "$bank/delivery_van/delivery_van_0000/splat.ply" --repo-type dataset --local-dir .
python -m scripts.install_sam3d_bank --bank "$bank" --target resources/SAM3D_WORKZONE \
  --ids barrel_0001 road_work_barrier_fence_0007 delivery_van_0000
```

In the replay command, change the asset root to `resources/SAM3D_WORKZONE`. Look for `drive_pass`, then inspect `outputs/workzone/turn-01/drive/rollout.json`.

## 7. Choose a vision-language model

Both live backends run the Manager, Scene Editor, pose calibration, Layout Agent and post-drive review. They send the request and visual evidence to the selected endpoint. Choose a server you trust with scene images. To prepare the shared asset bank for either command below, run `python -m scripts.install_sam3d_bank` once in the simulator environment. The replay examples use their own copies. To test the adapters without a server, see [CPU checks](#8-cpu-environment-and-tests).

### Qwen3-VL-32B

The paper used Qwen3-VL-32B. The [Qwen adapter](../agents/qwen_api.py) calls an OpenAI-compatible Chat Completions service. LATTE does not load the model into the simulator. If you already run a server, skip the launch command. Otherwise, use a separate model environment with [vLLM and Qwen3-VL-32B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct) and enough GPU memory. Allow at least five images per request for the final review.

```bash
vllm serve Qwen/Qwen3-VL-32B-Instruct --host 127.0.0.1 --port 8000 \
  --limit-mm-per-prompt '{"image":5}'
```

From the simulator shell, set the API root and the exact model name served by the endpoint. Keep `QWEN_VL_API_KEY` empty for a local server without authentication. For a protected server, set its key privately in that variable. The Qwen client never uses the Astra key.

```bash
export QWEN_VL_BASE_URL=http://127.0.0.1:8000/v1
export QWEN_VL_MODEL=Qwen/Qwen3-VL-32B-Instruct
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m agents.autoplan --backend qwen --engine drive \
  --ad-cuda "$POLICY_GPU" --turns 8 --out outputs/qwen-van \
  --prompt "A delivery van ahead drives forward four metres, then stops in the lane."
```

Set `VLM_TIMEOUT_SEC` and `VLM_MAX_TOKENS` to override the defaults of 3600 seconds and 4096 output tokens. The adapter uses temperature 0.2. Check `history.json` for the chosen backend, model and decisions. An incomplete response stops the request. Neither adapter switches providers automatically.

### Astra

In Bash, enter the key privately. The adapter reads `ASTRA_API_KEY` first and can also use `OPENAI_API_KEY`. Model access is required.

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

A live run can send the prompt, asset IDs and dimensions, road estimates, camera images, maps, sampled trajectory and failure feedback to the OpenAI Responses API. Requests use `store=False` and may incur charges. Keep personal information out of prompts and asset IDs. For a private subset, point `--asset-root` at a directory containing just the objects you want to expose. Keep local outputs, secrets, weights and datasets out of Git. Runtime logs may contain local paths. Only load trusted checkpoints and policy code.

### How the loop works

1. [AutoPlan](../agents/autoplan.py) observes an empty scene and asks for a complete placement. The [Qwen adapter](../agents/qwen_api.py) or [Astra adapter](../agents/astra_api.py) handles image and text requests.
2. [Scene trials](../agents/scene_trials.py) check catalog keys, finite parameters, footprint overlap and the initial ego position. They create scaled variants in each trial directory, preserving the source bank.
3. [The renderer](../sim/renderer.py) produces a preview. The Layout Agent checks the arrows, motion forecast, dimensions and street views. It can replace the layout, adjust scale or height, accept, or stop.
4. [The simulator](../sim/run.py) starts the selected policy at the initial pose. UniAD or VAD supplies the trajectory to iLQR. In `--goal passage` mode, a collision, route deviation, low clearance or step limit prompts another layout when the decision budget allows.
5. In the default `--goal scene` mode, live [visual review](../agents/visual_review.py) compares the prompt, selected camera frames, map, forecast and observed motion. A scene error (`revise`) sends the evidence back for another placement and drive within `--turns`. A truncated action can receive `partial`. A collision alone requires no edit. `scene_evaluated` records a terminal drive. Read `scene_review.json` for the visual verdict and `motion.json` for the measured trajectory checks.

Before placement, live runs render [four labeled views](../sim/profiles.py) of each selected moving asset and unmarked model. The reviewer identifies the view where the nose points right and the view where it faces the camera. The pair must agree with each other and any known axis. A moving asset needs confidence of at least 0.8. Three rejected readings stop planning. Inspect `profiles/` and `profiles.json`. The result is bound to the checkpoint and dimension files in the saved plan. The installed bank stays unchanged.

To exercise this path without a key, install the bundled assets and run the following in the simulator environment. The local SDK mock intentionally gives inconsistent views, corrects them, then requests a second drive after a two-metre initial run. The final van should travel four metres and stop. This tests the integration with scripted visual decisions.

```bash
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m scripts.offline_astra_check --engine drive \
  --motion-review --ad-cuda "$POLICY_GPU" --out outputs/motion-review
```

Each proposal replaces the full object list. Coordinates are metres in the initial ego frame, X right and Z forward. Yaw is in radians. See [directions and motion](METHODS.md#directions-and-motion) for headings. Local dimensions follow X span, Z span and height. The uniform scale is relative to the calibrated runtime object. Positive `lift_m` raises the object from estimated contact. See the [van](../examples/van_review.json), [bench](../examples/bench_review.json) and [collision recovery](../examples/cones_recovery.json) decisions.

Pass a prior `history.json` as `--responses` with `--backend replay`. Keep the same prompt, asset bank, policy and engine. Replay restores saved role choices and any visual verdicts. It reruns optimization, simulation and pose checks. A review marked `"source":"replay"` describes the earlier decision. Inspect the new trajectory for differences.

## 8. CPU environment and tests

Start at the repository root with Python 3.11 or 3.12. Use a fresh output name for each run.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python -m scripts.install_sam3d_bank --verify-only
python -m agents.autoplan --out outputs/demo
python -m pytest -q tests
```

On Windows, use `python -m venv .venv` and activate with `.\.venv\Scripts\Activate.ps1` in PowerShell. The scripted demo needs no API key, GPU or dataset. A synthetic van blocks a straight path. The second proposal changes its rotation, size and location. Expect `replan_required` followed by `toy_pass`. Open `outputs/demo/history.json` and the two `turn-*/map.png` files. Additional tests use PyTorch and plyfile. See [SCLO on CPU](METHODS.md#run-sclo-on-cpu).

The optional checks below exercise EIS and both SDK request formats. Local HTTP mocks verify image inputs and feedback after the first collision. Neither test needs model weights or a key.

```bash
python -m scripts.debug_eis_demo
python -m pip install openai==2.7.1
python -m scripts.offline_astra_check --out outputs/cpu-sdk
python -m scripts.offline_astra_check --backend qwen --out outputs/cpu-sdk-qwen
```

## 9. Sources

The simulator adapts [HUGSIM](https://github.com/hyzhou404/HUGSIM/tree/62c690d39fd90020e68a196bd8bcc1c4d4191f2e) under its [MIT notice](../licenses/HUGSIM.txt). See [software and data notices](THIRD_PARTY.md) for nuPlan, UniAD, VAD, Waymo and the example reconstructions.
