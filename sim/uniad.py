"""Run in the separate UniAD environment, with the policy checkout as cwd."""
from pathlib import Path
import importlib
import pickle
import sys

WEIGHTS = Path("ckpts/uniad_base_e2e.pth")


def motion_anchor():
    # The original UniAD_SIM archive ships data_temp but its config points to data.
    for folder in ("data", "data_temp"):
        path = Path(folder) / "others/motion_anchor_infos_mode6.pkl"
        if path.is_file():
            return path
    raise FileNotFoundError("Missing motion_anchor_infos_mode6.pkl in data/others or data_temp/others")


def reserve_plugin_name(registry, name):
    # Newer MMDetection releases provide names also registered by the UniAD plugin.
    # This runs only in the standalone inference process, before the first plugin import.
    cls = registry.module_dict.get(name)
    if cls is not None and cls.__module__.startswith("mmdet."):
        del registry.module_dict[name]


def main(output):
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from mmdet.apis import set_random_seed
    from mmdet.core.bbox.match_costs.builder import MATCH_COST
    from mmdet.models.builder import LOSSES
    from mmdet3d.models import build_model
    import numpy as np
    import torch
    from dataparser import parse_raw

    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"Missing policy checkpoint {WEIGHTS}")
    cfg = Config.fromfile("projects/configs/stage2_e2e/base_e2e.py")
    cfg.model.motion_head.anchor_info_path = str(motion_anchor())
    reserve_plugin_name(MATCH_COST, "DiceCost")
    reserve_plugin_name(LOSSES, "DiceLoss")
    if cfg.get("custom_imports"):
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**cfg.custom_imports)
    if cfg.get("plugin"):
        importlib.import_module(cfg.plugin_dir.rstrip("/").replace("/", "."))
    if output == Path("--check"):
        if not torch.cuda.is_available():
            raise RuntimeError("Policy GPU unavailable. Check the physical GPU ID.")
        print("UniAD imports, plugin, config, anchor, checkpoint path and GPU ready.")
        return
    torch.backends.cudnn.benchmark = cfg.get("cudnn_benchmark", False)
    set_random_seed(0, deterministic=False)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    if cfg.get("fp16") is not None:
        wrap_fp16_model(model)
    checkpoint = load_checkpoint(model, str(WEIGHTS), map_location="cpu")
    for key in ("CLASSES", "PALETTE"):
        if key in checkpoint.get("meta", {}):
            setattr(model, key, checkpoint["meta"][key])
    model = MMDataParallel(model, device_ids=[0]).eval()
    cameras = ["CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT",
               "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]
    norm = dict(mean=np.array([103.530, 116.280, 123.675]), std=np.ones(3), to_rgb=False)
    while True:
        with (output / "obs_pipe").open("rb") as pipe:
            raw = pickle.loads(pipe.read())
        if raw == "Done":
            return
        data = parse_raw(raw, cameras, norm)
        with torch.no_grad():
            results = model(return_loss=False, rescale=True, **data)
        plan = results[0]["planning"]["result_planning"]["sdc_traj"][0].detach().cpu().numpy()
        with (output / "plan_pipe").open("wb") as pipe:
            pipe.write(pickle.dumps(plan))


if __name__ == "__main__":
    main(Path(sys.argv[1]))

