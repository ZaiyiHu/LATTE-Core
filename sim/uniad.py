"""Modified UniAD_SIM / VAD_SIM inference entry point. See docs/THIRD_PARTY.md.

LATTE adds policy selection, plugin compatibility, checkpoint resolution and FIFO I/O.
Run with the selected checkout as cwd.
"""
from queue import Queue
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


def vad_plan(prediction):
    """VAD predicts conditional displacement sequences in lidar coordinates."""
    import numpy as np
    modes = np.asarray(prediction["ego_fut_preds"])
    command = np.asarray(prediction["ego_fut_cmd"]).reshape(-1)
    if (modes.ndim != 3 or modes.shape[0] != len(command) or modes.shape[-1] != 2
            or not modes.shape[1] or not np.isfinite(modes).all()
            or not np.isin(command, [0, 1]).all() or np.count_nonzero(command) != 1):
        raise ValueError("Invalid VAD modes or command")
    return np.cumsum(modes[command.argmax()], axis=0)


def main(output, policy):
    # MMDet3D rc6 requires NetworkX 2.2, which imports the pre-3.9 name.
    # Resolve it only while loading NetworkX in this dedicated process.
    import fractions
    import math
    if not hasattr(fractions, "gcd"):
        fractions.gcd = math.gcd
        try:
            import networkx  # noqa: F401
        finally:
            del fractions.gcd
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from mmdet.apis import set_random_seed
    from mmdet.core.bbox.match_costs.builder import MATCH_COST
    from mmdet.models.builder import LOSSES
    from mmdet3d.models import build_model
    import numpy as np
    import torch
    vad = policy == "vad"
    if vad:
        # VAD_SIM imports the pre-1.0 MMDet3D name. The point-to-box
        # operator now lives in MMCV. Scope the alias to this policy process.
        from types import ModuleType
        from mmcv.ops import points_in_boxes_part
        name = "mmdet3d.ops.roiaware_pool3d"
        legacy = ModuleType(name)
        legacy.points_in_boxes_gpu = points_in_boxes_part
        sys.modules.setdefault(name, legacy)
        sys.path.insert(0, str(Path("tools/closeloop").resolve()))
    from dataparser import parse_raw
    weights = Path("ckpts/VAD_base.pth") if vad else WEIGHTS
    history = Queue()

    if not weights.is_file():
        raise FileNotFoundError(f"Missing policy checkpoint {weights}")
    config = "VAD/VAD_base_e2e.py" if vad else "stage2_e2e/base_e2e.py"
    cfg = Config.fromfile("projects/configs/" + config)
    if not vad:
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
        print(policy, "imports, plugin, config, checkpoint path and GPU ready.")
        return
    torch.backends.cudnn.benchmark = cfg.get("cudnn_benchmark", False)
    set_random_seed(0, deterministic=False)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    if cfg.get("fp16") is not None:
        wrap_fp16_model(model)
    checkpoint = load_checkpoint(model, str(weights), map_location="cpu")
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
        if vad:
            data = parse_raw(raw, cameras, norm, history)
            data.pop("raw_imgs", None)
        else:
            data = parse_raw(raw, cameras, norm)
        with torch.no_grad():
            results = model(return_loss=False, rescale=True, **data)
        if vad:
            plan = vad_plan(results[0]["pts_bbox"])
        else:
            plan = results[0]["planning"]["result_planning"]["sdc_traj"][0].detach().cpu().numpy()
        with (output / "plan_pipe").open("wb") as pipe:
            pipe.write(pickle.dumps(plan))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])

