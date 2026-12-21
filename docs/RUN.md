# Reproduce a Waymo drive on Linux

Use Bash at the repository root. For the [CPU demo](../README.md#quick-start), see the [environment commands](#8-cpu-environment-and-tests). Start a fresh shell for this guide. Use a local filesystem with named pipes. Use one NVIDIA GPU for rendering or two for a full drive, with compatible drivers. For preview only, skip all Python 3.9 and policy commands, including the policy checkout and checkpoint. The reference setup uses CUDA 11.8, Python 3.11.10 for rendering and Python 3.9.23 for UniAD. Use the physical device IDs reported by `nvidia-smi` and keep the same shell throughout.

```bash
export SIM_GPU=0 POLICY_GPU=1
export LATTE_POLICY_TIMEOUT=600
export PYTHONNOUSERSITE=1
unset PYTHONPATH
nvidia-smi
python3.11 -m venv --copies .venv-sim
python3.9 -m venv --copies .venv-policy
source .venv-sim/bin/activate
export LATTE_UNIAD_PYTHON="$PWD/.venv-policy/bin/python"
```

Substitute the paths to your base Python interpreters if needed. Never use `--system-site-packages`. For a full drive, keep both environments separate. When returning to an existing installation, activate the simulator and export the same variables again. Without `LATTE_UNIAD_PYTHON` the launcher falls back to the legacy Conda environment named `uniad`.

## 1. Install the two environments

Choose A or B. The code ZIP does not include dependency wheels, upstream repositories, weights or datasets. The two requirements files target different PyTorch versions. Installing both in one environment will break the setup.

### A. Local wheels, no network

The offline validation used fresh virtual environments with local packages reconstructed from installed distributions, including precompiled CUDA extensions. It verified installation and execution on the test hardware. It did not test a fresh download or source compilation. For your own offline setup, provide complete, trusted wheel directories matching both Python ABIs, Linux platform and GPU architecture. The examples assume sibling directories `../wheels/sim` and `../wheels/policy`. The simulator needs the exact fork and revisions from B, including the GPU-specific tiny-cuda-nn binding. The policy needs MMCV with compiled operators.

```bash
python -m pip install --no-index --find-links ../wheels/sim \
  -r requirements-gpu.txt torch==2.4.1+cu118 gsplat==1.2.0 tinycudann==2.0 \
  setuptools==78.1.0 wheel packaging ninja
"$LATTE_UNIAD_PYTHON" -m pip install --no-index --find-links ../wheels/policy \
  -r requirements-policy.txt
```

### B. Network and source builds

Use a matching CUDA 11.8 development toolkit, compatible C++ compiler, Git and Ninja. Check `nvcc --version` and point `CUDA_HOME` to its installation if detection fails. The Python requirements describe the inference stack. They do not install the CUDA toolkit. The commands below are a build recipe. This route was not verified from an empty network cache.

```bash
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install ninja wheel packaging setuptools==78.1.0 -r requirements-gpu.txt
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m pip install --no-build-isolation \
  'git+https://github.com/hyzhou404/HUGSIM_splat.git@88f2a40c4e2f6bafde2beeaba6c43bbb0ccb1f5f'
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m pip install --no-build-isolation \
  'git+https://github.com/NVlabs/tiny-cuda-nn.git@2e757bbe781db59c4980d389d7dccbf5edc09669#subdirectory=bindings/torch'

"$LATTE_UNIAD_PYTHON" -m pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 \
  --index-url https://download.pytorch.org/whl/cu118
"$LATTE_UNIAD_PYTHON" -m pip install wheel ninja packaging==24.2 numpy==1.22.4 \
  setuptools==60.2.0 opencv-python==4.11.0.86 yapf==0.40.1
CUDA_VISIBLE_DEVICES="$POLICY_GPU" MMCV_WITH_OPS=1 FORCE_CUDA=1 \
  "$LATTE_UNIAD_PYTHON" -m pip install --no-build-isolation \
  'git+https://github.com/open-mmlab/mmcv.git@f4167fe1e3d106cd641708d269ddbff568393437'
"$LATTE_UNIAD_PYTHON" -m pip install --no-build-isolation -r requirements-policy.txt
```

### Check both installations

```bash
python -m pip check
"$LATTE_UNIAD_PYTHON" -m pip check
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -c 'import torch, tinycudann, roma, inspect; from gsplat.rendering import rasterization; assert torch.cuda.is_available() and "smts" in inspect.signature(rasterization).parameters'
python -m scripts.offline_astra_check --out outputs/sdk
```

The SDK test should print `toy_pass`. If the renderer check fails, verify the HUGSIM fork of gsplat and the tiny-cuda-nn compute capability. A stock gsplat wheel with the same version can lack semantic channels.

## 2. Prepare scene, policy and assets

Use trusted inputs. The simulation reads Python checkpoints and pickles and executes the policy plugin. Keep them outside Git. Extract [113792265837_0_200.zip](https://huggingface.co/datasets/XDimLab/HUGSIM/blob/main/scenes/waymo/113792265837_0_200.zip) from the [HUGSIM dataset](https://huggingface.co/datasets/XDimLab/HUGSIM). The Hub preview may fail to parse the dataset. Use its file listing. Avoid an extra `waymo/` or duplicate scene directory. Place the authorized reconstruction and the [UniAD_SIM checkout](https://github.com/hyzhou404/UniAD_SIM/tree/5fb279e39912a5ac7f58e00d56b065cadcd0a749) at the following paths, or symlink the corresponding directories. Use the [stage 2 E2E checkpoint](https://github.com/OpenDriveLab/UniAD/releases/download/v1.0.1/uniad_base_e2e.pth). Keep the complete `projects/` tree and the archive's `data_temp/` directory. No training dataset or policy source edits are required for this example.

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

The adapter looks in `data/others/` first and falls back to `data_temp/others/`. It resolves the two Dice registration conflicts inside the policy process. The preflight checks imports, plugin registration, configuration, anchor and checkpoint presence and CUDA visibility. Actual weight loading happens during the drive.

```bash
scene=resources/HUGSIM_data/scenes/113792265837_0_200
for f in cfg.yaml ground_param.pkl scene.pth; do test -s "$scene/$f" || { echo "Missing $f"; exit 1; }; done
bash sim/policy.sh "$POLICY_GPU" --check
```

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

### Run the three-agent SCLO example

Follow [the four-cone walkthrough](METHODS.md#run-sclo-in-hugsim) to execute the Manager and Editor transcript, optimize the initial poses and drive the refined layout. Use the same shell and GPU settings. The two fixed presets above preserve their original poses.

## 4. Test collision recovery

This optional test uses the original eight-cone recovery example. Install the bundled objects once into `resources/SAM3D_ASSETS/` for commands that use the shared bank. Reuse converted objects only if built with this version and catalog. Keep older outputs separate. Existing directories are protected against replacement.

```bash
python -m scripts.install_sam3d_bank
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m scripts.offline_astra_check --engine drive --ad-cuda "$POLICY_GPU" --out outputs/recovery
```

Expect a deliberate first collision, `replan_required` and finally `drive_pass` if the revised eight-cone layout passes. The real Responses SDK receives six scripted replies via a local HTTP mock. The Manager and Scene Editor bind eight cones. The Layout Agent proposes and accepts two layouts, each refined by SCLO. No API key or live model is used. The test checks collision feedback and runs actual rendering, UniAD inference and iLQR control on both drives. The second drive starts again from the initial pose. Live model results can differ.

## 5. Inspect the result

* Open `outputs/recovery/history.json` and `sdk-mock-trace.json` for decisions and feedback. Check `turn-01/drive/rollout.json` for the failure and `turn-03/drive/rollout.json` for the revised trajectory. The MP4 shows pre-action frames. The trace records post-action poses.
* Passing requires the final reference index, zero sampled collisions and minimum foreground clearance of at least 0.5 m. Foreground checks use oriented rectangles and background checks use scene points. These simulation checks do not establish real-world safety.
* A short `--max-steps` test is incomplete. A stopped or exhausted AutoPlan run exits with code 2. If the policy exits, read `turn-*/drive/output.txt` and `turn-*/policy.log` locally. Check GPU availability and the policy interpreter. The guide allows 600 seconds per FIFO exchange for cold starts. The code defaults to 180 seconds when `LATTE_POLICY_TIMEOUT` is unset.
* Keep logs, camera images and trajectories private. For online inference, read the [Astra instructions](#7-use-astra) before sending any images.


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
  --engine drive --ad-cuda "$POLICY_GPU" --asset-root resources/SAM3D_CURATED \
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

## 7. Use Astra

For live GPU runs, the Manager and Scene Editor run before the Layout Agent. See [role contracts and replay](METHODS.md) and [building missing objects](IGAC.md). First install the three examples into the shared runtime directory with `python -m scripts.install_sam3d_bank` if you have not already done so. The reproduction commands above keep their converted copies private to each run. Only enable this after checking the local examples and permissions for the scene images. In Bash, enter the key privately. No key is included. The adapter reads `ASTRA_API_KEY` first and can also use `OPENAI_API_KEY`. Model access is required.

```bash
read -rsp "Astra API key " ASTRA_API_KEY
echo
export ASTRA_API_KEY
export ASTRA_MODEL=gpt-6.3-astra
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m agents.autoplan --backend astra --engine drive \
  --ad-cuda "$POLICY_GPU" --turns 8 --min-clearance 0.5 --out outputs/live \
  --prompt "Park a delivery van along the right curb and leave room to pass."
unset ASTRA_API_KEY
```

A live run can send the prompt, asset IDs and dimensions, road estimates, camera images, maps, sampled trajectory and failure feedback to the OpenAI Responses API. Requests use `store=False` and may incur charges. Keep personal information out of prompts and asset IDs. For a private subset, point `--asset-root` at a directory containing just the objects you want to expose. Keep local outputs, secrets, weights and datasets out of Git. Runtime logs may contain local paths. Only load trusted checkpoints and policy code.

### How the loop works

1. [AutoPlan](../agents/autoplan.py) observes an empty scene and asks for a complete placement. The [Astra adapter](../agents/astra_api.py) handles image and text requests.
2. [Scene trials](../agents/scene_trials.py) check catalog keys, finite parameters, footprint overlap and the initial ego position. They create scaled variants in each trial directory, preserving the source bank.
3. [The renderer](../sim/renderer.py) produces a preview. The reviewer can revise, accept or stop. Road margins and long-axis angles are estimates. Use the camera to disambiguate front and rear.
4. [The simulator](../sim/run.py) restarts UniAD from the initial pose for each accepted drive. A collision, route deviation, low clearance or step limit prompts another layout. Replanning changes object placement between drives. UniAD and iLQR control the vehicle throughout.

Each proposal replaces the full object list. Coordinates are world metres, X right and Z forward. Yaw is in radians. Local dimensions follow X span, Z span and height. The uniform scale is relative to the calibrated runtime object. Positive `lift_m` raises the object from estimated contact. See the [van](../examples/van_review.json), [bench](../examples/bench_review.json) and [collision recovery](../examples/cones_recovery.json) decisions. A prior `history.json` can also be used with `--responses` and `--backend replay`. Use the same asset bank and engine. The saved plan restores role bindings and the original layout proposals are optimized again. Scripted choices and online model choices can produce different results.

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

Two optional offline checks exercise the EIS metric and the Responses SDK. The SDK check uses a local HTTP mock that verifies image inputs and feedback after the first collision.

```bash
python -m scripts.debug_eis_demo
python -m pip install openai==2.7.1
python -m scripts.offline_astra_check --out outputs/cpu-sdk
```

## 9. Sources

The simulator adapts [HUGSIM](https://github.com/hyzhou404/HUGSIM/tree/62c690d39fd90020e68a196bd8bcc1c4d4191f2e) under its [MIT notice](../licenses/HUGSIM.txt). The policy adapter retains the [UniAD license](../licenses/UniAD.txt). The example Gaussian reconstructions were built from web imagery with SAM 3D.
