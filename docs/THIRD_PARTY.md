# Third-party software and data

Original LATTE software is distributed under the [MIT license](../LICENSE). The following upstream terms and notices remain separate.

| Component | Source and notice | How LATTE uses it |
| --- | --- | --- |
| Simulation | [HUGSIM](https://github.com/hyzhou404/HUGSIM/tree/62c690d39fd90020e68a196bd8bcc1c4d4191f2e), [MIT notice](../licenses/HUGSIM.txt) | The simulator, camera setup, process launcher, controllers and geometry utilities are adapted for the Waymo preset, per-step actor updates and rollout logging. |
| Tracking | [nuPlan devkit](https://github.com/motional/nuplan-devkit), [Copyright 2021 Motional](https://github.com/motional/nuplan-devkit/blob/master/LICENSE.txt), [Apache 2.0 text](../licenses/UniAD.txt) | `sim/ilqr/lqr_solver.py` and `sim/ilqr/utils.py` include adapted iLQR and tracker code via HUGSIM. They use local vehicle parameters and NumPy helpers. |
| Driving policies | [UniAD_SIM](https://github.com/hyzhou404/UniAD_SIM/tree/5fb279e39912a5ac7f58e00d56b065cadcd0a749) and [VAD_SIM](https://github.com/hyzhou404/VAD_SIM/tree/0c749670c4b0883d3cf5763ee3917703c33d9aa4), [Apache 2.0 text](../licenses/UniAD.txt) | The modified policy runner and UniAD camera parser live in `sim/uniad.py` and `sim/dataparser.py`. VAD loads its parser from the external checkout. Obtain upstream code and weights separately under their own terms. |

## Scene and media

The driving examples and comparison GIFs show research illustrations from [HUGSIM reconstructions](https://huggingface.co/datasets/XDimLab/HUGSIM) of the [Waymo Open Dataset](https://waymo.com/open/). The [Waymo Dataset License Agreement for Non-Commercial Use](https://waymo.com/open/terms/) governs use of the dataset and its derivatives. Scene files and policy checkpoints are separate downloads.

```bibtex
@misc{waymo_open_dataset,
  title = {Waymo Open Dataset: An autonomous driving dataset},
  website = {\url{https://www.waymo.com/open}},
  year = {2019-2025}
}
```

## Assets and refinement

The three example PLYs and object previews use [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) reconstructions from web images. Source photographs stay outside the repository. See the [asset guide](RUN.md#6-optional-full-bank) for the full collection.

The optional [video tool](../bonus/README.md) uses Stable Diffusion 2.1 Base through [Diffusers](https://github.com/huggingface/diffusers). Obtain weights under the model provider’s terms. The MIT license for LATTE code excludes assets, imagery, branding, datasets and model weights.
