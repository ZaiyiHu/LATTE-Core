"""Isolated SAM 3 and SAM 3D Objects inference, adapted from LATTE's workers."""
import argparse
import os
from pathlib import Path
import sys


def segment(image_file, output, prompt):
    import numpy as np
    from PIL import Image
    sys.path.insert(0, os.environ["SAM3_ROOT"])
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    model = build_sam3_image_model(checkpoint_path=os.environ["SAM3_CHECKPOINT"])
    processor = Sam3Processor(model)
    image = Image.open(image_file).convert("RGB")
    result = processor.set_text_prompt(state=processor.set_image(image), prompt=prompt)
    masks = result["masks"]
    if len(masks) == 0:
        raise ValueError("SAM 3 found no mask. Refine the crop or prompt.")
    scores = result.get("scores")
    index = int(scores.argmax()) if scores is not None else 0
    mask = masks[index].detach().cpu().numpy().squeeze() > 0.5
    if mask.shape != (image.height, image.width) or not mask.any() or mask.all():
        raise ValueError("Invalid, empty or full-frame mask")
    Image.fromarray(mask.astype(np.uint8) * 255).save(output / "0.png")


def lift(image_file, output):
    root = Path(os.environ["SAM3D_ROOT"]).resolve()
    os.chdir(root)
    sys.path.insert(0, str(root / "notebook"))
    from inference import Inference, load_image, load_single_mask

    inference = Inference(str(root / "checkpoints/hf/pipeline.yaml"), compile=False)
    result = inference(load_image(str(image_file)), load_single_mask(str(output), index=0), seed=42)
    result["gs"].save_ply(str(output / "splat.ply"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["mask", "lift"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--prompt")
    args = parser.parse_args()
    folder = args.directory.resolve()
    image = folder / "crop.png"
    if args.stage == "mask":
        segment(image, folder, args.prompt)
    else:
        lift(image, folder)
