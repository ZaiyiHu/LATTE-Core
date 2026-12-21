# Build a missing object

Use this workflow when the installed bank lacks a requested object. The [four-cone example](METHODS.md#run-sclo-in-hugsim) runs independently of this optional stack.

## 1. Prepare separate inference environments

Start with the [Linux simulator environment](RUN.md). Install [SAM 3](https://github.com/facebookresearch/sam3/tree/757bbb0206a0b68bee81b17d7eb4877177025b2f) and [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects/tree/afdf6a31522d038c44c68a0bb57aa68827380797) in their own environments following their installation instructions. Obtain the respective checkpoint permissions from [SAM 3](https://huggingface.co/facebook/sam3) and [SAM 3D Objects](https://huggingface.co/facebook/sam-3d-objects). The reconstruction worker needs the full pipeline and its dependent weights.

Return to the simulator shell at the LATTE root. Set the five paths below to your installations. For a reference pool with several candidates, install Sentence Transformers in the simulator environment and cache [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), or set `ASSET_RAG_MODEL` to a local snapshot. A single candidate skips ranking.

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

## 2. Choose references

Start with a clear photo you can use. For optional web discovery, the command below queries Wikimedia Commons and lists candidate source pages. It sends the query to Commons. Inspect the source, permissions and object quality before choosing a photo. Add `--fetch` with a fresh output folder to save candidates locally.

```bash
python -m scripts.reference_search "traffic cone" --out outputs/discovery
```

Place a photo at `resources/references/cone.jpg` and save this JSON as `resources/references/cone.json`. Image paths are relative to the spec file. The box is normalized left, top, right, bottom. The example uses the whole image. Choose a crop with a little room around the complete object.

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

For several photos, add entries or copy the reviewed `references` array from `candidates.json`. MiniLM ranks captions against the query by normalized embedding similarity. It does not inspect image pixels. To have Astra localize the object and refine the mask prompt, configure [the API](RUN.md#7-use-astra) and add `--astra-crop`. This sends the chosen image and query to the model. The default uses the supplied box and prompt locally.

## 3. Reconstruct and register

```bash
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m scripts.igac resources/references/cone.json \
  --asset-root resources/NEW_BANK --out outputs/new-cone
```

Inspect `crop.png`, `0.png` and `splat.ply` in the output folder. The [workers](../scripts/igac_worker.py) segment with SAM 3, then reconstruct from the image and mask with SAM 3D Objects at seed 42. An empty or full-frame mask stops the build. The [installer](../scripts/igac.py) sets scale from the nominal height, aligns elongated footprints to X and applies the optional yaw offset. Inspect both ends before assigning a facing label. For an object of unknown orientation, use `unknown`.

The runtime folder `resources/NEW_BANK/traffic_cone_9000/` contains `gs.pth`, `wlh.json` and `asset.json`. Existing IDs are protected. Keep all reference images and intermediate files local.

## 4. Drive with the new object

Use the same four-cone plan, replacing the bundled ID with the new one. The following commands run in Bash.

```bash
sed 's/traffic_cone_0000/traffic_cone_9000/g' examples/sclo_plan.json > outputs/custom-plan.json
sed 's/traffic_cone_0000/traffic_cone_9000/g' examples/sclo_review.json > outputs/custom-review.json
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m agents.autoplan --backend replay --engine drive \
  --asset-root resources/NEW_BANK --ad-cuda "$POLICY_GPU" \
  --plan outputs/custom-plan.json --responses outputs/custom-review.json \
  --prompt "Place four spaced cones on the right side of the road." --out outputs/custom-drive
```

To run construction inside the Scene Editor, use a fresh bank, skip step 3 and add `--igac resources/references/cone.json` to this command. Create `outputs/` first if necessary. Repeat `--igac` for additional missing categories. Only explicitly supplied specs can trigger a build. With `--backend astra`, omit the transcript files to let the three agents make the decisions. A change in shape or heading may require a revised proposal.
