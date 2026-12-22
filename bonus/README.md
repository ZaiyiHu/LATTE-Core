# Bonus · Refine one object in a recorded drive

Make a front-camera preview from a completed LATTE drive. Pick one inserted object, review seven diffusion edits of a reference crop, then project your choice onto the visible surface across the clip. The source video, 3D assets, policy inputs, BEV and scores stay unchanged.

## 1. Extract the object

Start with a [completed Waymo drive](../docs/RUN.md#evaluate-a-van-scene). Run from the repository root with the simulator environment and reconstruction still available. Use a fresh output directory for each command.

```bash
source .venv-sim/bin/activate
export SIM_GPU=0
TURN=outputs/moving-uniad/run/turn-01
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m bonus.extract "$TURN" \
  --object-id 1 --out outputs/van-track
```

Use the integer `id` from `placements.json`. Extraction replays the recorded poses and controllers, checks the front view against the camera mosaic, and stores per-frame images, masks, depth and camera-relative poses. If you moved the reconstruction, pass `--hugsim-root` with the same data root you used for the drive.

## 2. Preview the choices

Use a separate Python 3.10 environment for diffusion. The following versions were used on Linux with an NVIDIA GPU. Set `SD_MODEL` to a local **Stable Diffusion 2.1 Base** Diffusers directory with `model_index.json` and safetensors weights. Obtain the weights separately under their model terms. The command reads local files only.

```bash
deactivate
python3.10 -m venv .venv-visual
source .venv-visual/bin/activate
python -m pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install numpy==1.26.4 opencv-python-headless==4.11.0.86 Pillow==11.3.0 \
  diffusers==0.34.0 transformers==4.53.2 accelerate==1.8.1 \
  safetensors==0.5.3 huggingface-hub==0.33.4
export SD_MODEL=models/stable-diffusion-2-1-base
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m bonus.refine preview outputs/van-track \
  --model "$SD_MODEL" --out outputs/van-options \
  --description "rear view of a white commercial cargo van, twin closed metal doors, black door handles, vertical red tail lamps, black bumper"
```

Open `outputs/van-options/preview.png`. The first tile shows the original. Compare the numbered options for direction, shape, lights, lettering and small parts. The ranking uses edges, detail and color. A high score can still put a windshield on the back of a bus.

Describe the parts you can actually see. If the automatic crop is unhelpful, retry with a different output directory and, for example, `--frame 0 --context 1.7`. Frame numbers start at zero. The tool skips small and edge-clipped references. If none of the options preserve the object, keep the original.

## 3. Render a separate video

Replace `1` with the number you selected. This step runs on CPU.

```bash
python -m bonus.refine render outputs/van-track \
  --options outputs/van-options --choice 1 --out outputs/van-preview
```

Play `outputs/van-preview/refined.mp4` at the recorded frame rate. Check close passes, turns and occlusions. The renderer uses object motion and depth to reuse one texture. It keeps the original pixels where it cannot match a surface. Newly visible sides can stretch, and generated markings or lights can change the apparent meaning of a scene. Use the original recording for evaluation.

`summary.json` records the selected frame, description, seed, strength, frame count and per-frame blend coverage. Run `python -m unittest bonus.test_refine` for the offline geometry and video checks. These checks require only NumPy and OpenCV.
