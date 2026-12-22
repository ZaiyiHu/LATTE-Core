# Bonus · Video refinement

Create a separate front-camera video after a drive. Diffusion edits one reference crop. The renderer projects the chosen texture through the clip using object motion, depth and visibility. The original recording, policy inputs and scores stay unchanged.

## 1. Extract an object

Complete the [moving van drive](../docs/RUN.md#evaluate-a-van-scene). Run from the repository root with the same reconstruction and a fresh output directory for each step.

```bash
source .venv-sim/bin/activate
export SIM_GPU=0
TURN=outputs/moving-uniad/run/turn-01  # For VAD use outputs/moving-vad/run/turn-01
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m bonus.extract "$TURN" \
  --object-id 1 --out outputs/van-track
```

Choose an `id` from `placements.json`. The extractor saves images, masks, depth and poses. For a custom data root, pass `--hugsim-root`.

## 2. Preview seven textures

Use Python 3.10 on Linux with an NVIDIA GPU. The [SD 2.1 Base community mirror](https://huggingface.co/sd2-community/stable-diffusion-2-1-base/tree/4e63672c03103b6c636b8fb4119ba982469b2955) provides the Diffusers files under Open RAIL++-M. If you already have the model, set `SD_MODEL` to the folder containing `model_index.json` and skip the 5.16 GB download.

```bash
deactivate
python3.10 -m venv .venv-visual
source .venv-visual/bin/activate
python -m pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install numpy==1.26.4 opencv-python-headless==4.11.0.86 Pillow==11.3.0 \
  diffusers==0.34.0 transformers==4.53.2 accelerate==1.8.1 \
  safetensors==0.5.3 huggingface-hub==0.33.4
export SD_MODEL=models/stable-diffusion-2-1-base
huggingface-cli download sd2-community/stable-diffusion-2-1-base \
  --revision 4e63672c03103b6c636b8fb4119ba982469b2955 --local-dir "$SD_MODEL" \
  --include 'model_index.json' '*/*.json' 'tokenizer/merges.txt' \
    'text_encoder/model.safetensors' 'unet/diffusion_pytorch_model.safetensors' \
    'vae/diffusion_pytorch_model.safetensors'
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m bonus.refine preview outputs/van-track \
  --model "$SD_MODEL" --out outputs/van-options \
  --description "rear view of a white commercial cargo van, twin closed metal doors, black door handles, vertical red tail lamps, black bumper"
```

Open `outputs/van-options/preview.png`. Compare each numbered tile with the original. Check the facing direction, lights and markings. The ranking uses detail and color, so a sharp image can still show the wrong side.

Describe visible parts. To try another reference, add `--frame 0 --context 1.7` and change `--out`. Frames start at zero. Pick a larger object away from the edge if no reference qualifies.

## 3. Export your choice

Replace `1` with the selected tile number. This step runs on CPU.

```bash
python -m bonus.refine render outputs/van-track \
  --options outputs/van-options --choice 1 --out outputs/van-preview
```

Play `outputs/van-preview/refined.mp4` and inspect turns and occlusions. A single texture can stretch at large viewpoint changes. Use the original recording for evaluation.

`summary.json` stores the reference, description, seed, strength and per-frame coverage. Run `python -m unittest bonus.test_refine` with NumPy and OpenCV for the offline checks.
