# Build a missing object

Turn a reference photo into a new Gaussian splat. The [four-cone example](METHODS.md#run-sclo-in-hugsim) also runs with the bundled assets.

## 1. Prepare separate inference environments

Set up the [Linux simulator environment](RUN.md). Install [SAM 3](https://github.com/facebookresearch/sam3/tree/757bbb0206a0b68bee81b17d7eb4877177025b2f) and [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects/tree/afdf6a31522d038c44c68a0bb57aa68827380797) in separate environments using their pinned instructions. Request checkpoint access for [SAM 3](https://huggingface.co/facebook/sam3) and [SAM 3D Objects](https://huggingface.co/facebook/sam-3d-objects). Download the full SAM 3D pipeline and its dependent weights.

Return to the LATTE root in the simulator shell. Adjust the five paths below. For one photo, skip the final two commands. For several, install Sentence Transformers, then cache [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) or set `ASSET_RAG_MODEL` to a local snapshot.

```bash
export SAM3_ROOT="$PWD/external/sam3"
export SAM3_CHECKPOINT="$SAM3_ROOT/sam3_checkpoints/sam3.pt"
export SAM3D_ROOT="$PWD/external/sam-3d-objects"
export SAM3_PYTHON="$PWD/.venv-sam3/bin/python"
export SAM3D_PYTHON="$PWD/.venv-sam3d/bin/python"
test -x "$SAM3_PYTHON" && test -x "$SAM3D_PYTHON"
test -s "$SAM3_CHECKPOINT" && test -s "$SAM3D_ROOT/checkpoints/hf/pipeline.yaml"
python -m pip install sentence-transformers==5.2.2 transformers==4.57.6
python -m pip check
```

### Preload the reconstruction backbones

The pipeline uses [MoGe](https://huggingface.co/Ruicheng/moge-vitl) and [DINOv2 ViT-L/14 with registers](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8). For offline use, preload both with the Hugging Face CLI and Torch Hub paths below. Use absolute paths because workers change directories. Skip downloads for cached files.

```bash
export DINOV2_ROOT="$PWD/external/dinov2"
export TORCH_HOME="$PWD/resources/torch"
git clone https://github.com/facebookresearch/dinov2.git "$DINOV2_ROOT"
git -C "$DINOV2_ROOT" checkout 7764ea0f912e53c92e82eb78a2a1631e92725fc8
mkdir -p "$TORCH_HOME/hub/checkpoints"
curl -fL https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth \
  -o "$TORCH_HOME/hub/checkpoints/dinov2_vitl14_reg4_pretrain.pth"
echo "36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51  $TORCH_HOME/hub/checkpoints/dinov2_vitl14_reg4_pretrain.pth" | sha256sum -c -
hf download Ruicheng/moge-vitl
```

`DINOV2_ROOT` selects the local DINOv2 checkout. Keep its weights under `TORCH_HOME`. The Hugging Face cache covers MoGe separately.

The worker moves each stage from host RAM to the GPU in sequence and decodes Gaussian splats. If VRAM allows, set `export LATTE_IGAC_OFFLOAD=0` before step 3 to keep the models on GPU. On shared GPUs, `LATTE_IGAC_GPU_FRACTION` caps each worker’s PyTorch allocator as a fraction of device memory.

## 2. Choose references

Choose a clear photo you have permission to use. This optional search sends your query to Wikimedia Commons. Review source pages, permissions and image quality. Add `--fetch` with a fresh output directory to save candidates.

```bash
python -m scripts.reference_search "traffic cone" --out outputs/discovery
```

Save the photo as `resources/references/cone.jpg` and this spec as `resources/references/cone.json`. Image paths are relative to the spec. The normalized box gives left, top, right and bottom. This example uses the full frame. Leave a small margin around the object.

```json
{
  "query": "single traffic cone",
  "asset_key": "traffic_cone_9000",
  "height_m": 0.8,
  "yaw_offset_rad": 0,
  "facing_at_yaw_zero": "unconstrained",
  "references": [
    {"image": "cone.jpg", "caption": "orange traffic cone", "box": [0, 0, 1, 1], "prompt": "traffic cone"}
  ]
}
```

For multiple photos, add entries from `candidates.json` and adjust their image paths. MiniLM ranks captions by similarity to the query.

By default, LATTE uses the supplied box and mask prompt locally. To have a model choose them, use [Qwen](RUN.md#qwen3-vl-32b) with `--qwen-crop` or [Astra](RUN.md#astra) with `--astra-crop`. Both options send the selected image and query to the chosen endpoint.

## 3. Reconstruct and register

```bash
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m scripts.igac resources/references/cone.json \
  --asset-root resources/NEW_BANK --out outputs/new-cone
```

Check `crop.png`, the mask `0.png` and `splat.ply`. The [workers](../scripts/igac_worker.py) run SAM 3 segmentation and SAM 3D reconstruction with seed 42. If the mask is empty or fills the frame, adjust the crop or prompt and use a new output directory.

The [installer](../scripts/igac.py) scales to the specified height, aligns elongated footprints with X and applies the yaw offset. Check both ends before labeling the front. Use `unknown` if unsure.

Find `gs.pth`, `wlh.json` and `asset.json` under `resources/NEW_BANK/traffic_cone_9000/`. Choose an unused ID for each build. Keep reference images and intermediate files local.

## 4. Drive with the new object

Replace the bundled cone ID in the four-cone plan and replay it.

```bash
sed 's/traffic_cone_0000/traffic_cone_9000/g' examples/sclo_plan.json > outputs/custom-plan.json
sed 's/traffic_cone_0000/traffic_cone_9000/g' examples/sclo_review.json > outputs/custom-review.json
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m agents.autoplan --backend replay --engine drive \
  --asset-root resources/NEW_BANK --ad-cuda "$POLICY_GPU" \
  --plan outputs/custom-plan.json --responses outputs/custom-review.json \
  --prompt "Place four spaced cones on the right side of the road." --out outputs/custom-drive
```

## 5. Let the Scene Editor fill an empty bank

To test automatic registration, reuse step 4’s files with a fresh bank. This rebuilds the object and stops at the preview. Expect `Registered traffic_cone_9000` followed by `render_approved`.

```bash
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m agents.autoplan --backend replay --engine render \
  --asset-root resources/EMPTY_BANK --igac resources/references/cone.json \
  --plan outputs/custom-plan.json --responses outputs/custom-review.json \
  --prompt "Place four spaced cones on the right side of the road." --out outputs/editor-build
```

Repeat `--igac` for each missing category. The Editor builds only from supplied specs. For live planning, use `--backend qwen` or `--backend astra` and omit `--plan` and `--responses`.
