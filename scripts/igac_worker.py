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


def stage_models(pipeline):
    """Move only the current SAM 3D stage to CUDA in this single-use worker."""
    import torch

    def stage(method, *modules):
        def run(*args, **kwargs):
            try:
                for module in modules:
                    module.to(pipeline.device)
                return method(*args, **kwargs)
            finally:
                for module in modules:
                    module.cpu()
                torch.cuda.empty_cache()
        return run

    models = pipeline.models
    embeds = pipeline.condition_embedders
    pipeline.compute_pointmap = stage(pipeline.compute_pointmap, pipeline.depth_model.model)
    pipeline.sample_sparse_structure = stage(
        pipeline.sample_sparse_structure, models["ss_generator"], models["ss_decoder"],
        embeds["ss_condition_embedder"])
    pipeline.sample_slat = stage(
        pipeline.sample_slat, models["slat_generator"], embeds["slat_condition_embedder"])
    pipeline.decode_slat = stage(pipeline.decode_slat, models["slat_decoder_gs"])


def lift(image_file, output):
    from contextlib import ExitStack
    import torch
    from unittest.mock import patch
    root = Path(os.environ["SAM3D_ROOT"]).resolve()
    os.chdir(root)
    sys.path.insert(0, str(root / "notebook"))
    from inference import Inference, load_image, load_single_mask

    config = str(root / "checkpoints/hf/pipeline.yaml")
    local = os.getenv("DINOV2_ROOT")
    if local:
        # SAM 3D requests a GitHub ref even with cached weights. Redirect just
        # this dependency inside the isolated worker, never the parent process.
        hub_load = torch.hub.load

        def load(repo_or_dir, model, *args, **kwargs):
            if repo_or_dir.split(":")[0] == "facebookresearch/dinov2":
                repo_or_dir = local
                kwargs["source"] = "local"
                if model == "dinov2_vitl14_reg":
                    weights = Path(torch.hub.get_dir()) / "checkpoints/dinov2_vitl14_reg4_pretrain.pth"
                    if not weights.is_file():
                        raise FileNotFoundError(f"Missing cached DINOv2 weights at {weights}")
            return hub_load(repo_or_dir, model, *args, **kwargs)

    offload = os.getenv("LATTE_IGAC_OFFLOAD", "1") == "1"
    with ExitStack() as stack:
        if local:
            stack.enter_context(patch.object(torch.hub, "load", load))
        if offload:
            from sam3d_objects.pipeline.inference_pipeline import InferencePipeline
            name = "instantiate_and_load_from_pretrained"
            original = getattr(InferencePipeline, name)

            def on_cpu(self, *args, **kwargs):
                kwargs["device"] = "cpu"
                with torch.device("cpu"):
                    return original(self, *args, **kwargs)

            stack.enter_context(patch.object(InferencePipeline, name, on_cpu))
        inference = Inference(config, compile=False)
    image = load_image(str(image_file))
    mask = load_single_mask(str(output), index=0)
    pipeline = inference._pipeline
    if offload:
        stage_models(pipeline)
    # LATTE consumes only the Gaussian representation. Skip mesh decoding
    # and mesh-based pose refinement in both memory modes.
    result = pipeline.run(inference.merge_mask_to_rgba(image, mask), None, 42,
                          decode_formats=["gaussian"], with_layout_postprocess=False,
                          with_mesh_postprocess=False, with_texture_baking=False)
    result["gs"].save_ply(str(output / "splat.ply"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["mask", "lift"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--prompt")
    args = parser.parse_args()
    if os.getenv("LATTE_IGAC_GPU_FRACTION"):
        import torch
        torch.cuda.set_per_process_memory_fraction(float(os.environ["LATTE_IGAC_GPU_FRACTION"]))
    folder = args.directory.resolve()
    image = folder / "crop.png"
    if args.stage == "mask":
        segment(image, folder, args.prompt)
    else:
        lift(image, folder)
