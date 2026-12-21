from types import SimpleNamespace

import pytest

from sim.uniad import motion_anchor, reserve_plugin_name


def test_anchor_layouts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match="motion_anchor"):
        motion_anchor()
    for folder in ("data_temp", "data"):
        dest = tmp_path / folder / "others/motion_anchor_infos_mode6.pkl"
        dest.parent.mkdir(parents=True)
        dest.touch()
        assert motion_anchor().resolve() == dest


def test_reserve_only_mmdet_entries():
    external = SimpleNamespace(__module__="mmdet.models.losses.dice_loss")
    plugin = SimpleNamespace(__module__="projects.mmdet3d_plugin.losses")
    registry = SimpleNamespace(module_dict={"DiceLoss": external, "Other": external})
    reserve_plugin_name(registry, "DiceLoss")
    assert registry.module_dict == {"Other": external}
    reserve_plugin_name(registry, "DiceLoss")
    registry.module_dict["DiceLoss"] = plugin
    reserve_plugin_name(registry, "DiceLoss")
    assert registry.module_dict["DiceLoss"] is plugin
