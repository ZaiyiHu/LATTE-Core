<p align="center">
  <a href="https://zaiyihu.github.io/LATTE-ProjectPage/"><img src="docs/media/latte.png" width="300" alt="LATTE"></a>
</p>

<p align="center">
  <strong>Language-Driven Construction of 3D Driving Scenes for Closed-Loop AD Simulation</strong><br>
  ACM Multimedia 2026
</p>

<p align="center">
  <a href="https://zaiyihu.github.io/LATTE-ProjectPage/"><img src="docs/media/project.svg" alt="Project page"></a>
  <a href="https://doi.org/10.1145/3767308.3835614"><img src="docs/media/paper.svg" alt="ACM paper"></a>
  <a href="#asset-collection"><img src="docs/media/assets.svg" alt="Asset collection"></a>
  <a href="#citation"><img src="docs/media/cite.svg" alt="BibTeX"></a>
</p>

**LATTE** turns a prompt into a 3D driving scene. Three agents select assets and plan the layout. SCLO refines the poses, then UniAD or VAD drives through the scene in HUGSIM.

| [Cone corridor](examples/corridor_review.json) | [Curbside delivery](examples/roadside_review.json) |
| :---: | :---: |
| ![Two rows of cones form a winding lane](docs/media/corridor.png) | ![A van, cones and a bench line the right curb](docs/media/roadside.png) |
| *Create a winding lane with eight pairs of cones.* | *Park a van by the curb and leave room to pass.* |

[Replay these drives](docs/RUN.md#3-replay-the-bundled-examples) · [Choose a Waymo road](docs/RUN.md#choose-a-waymo-road) · [Paper to code](docs/METHODS.md#paper-to-code) · [Validation](docs/VALIDATION.md)

## Quick start

**CPU demo** · From the repository root, use a fresh Python 3.11 or 3.12 environment.

```bash
python -m pip install -r requirements-cpu.txt
python -m scripts.install_sam3d_bank --verify-only
python -m agents.autoplan --out outputs/demo
```

In `outputs/demo/`, compare `turn-01/map.png` and `turn-03/map.png` to see the van move. Look for `replan_required` followed by `toy_pass`. Next, [optimize a four-cone layout](docs/METHODS.md#run-sclo-on-cpu).

**Closed-loop drive** · Complete the [Linux GPU setup](docs/RUN.md) and replay the moving van with saved agent decisions.

> A delivery van ahead drives forward four metres, then stops in the lane.

```bash
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m scripts.reproduce --scene moving_van \
  --drive --policy uniad --ad-cuda "$POLICY_GPU" --out outputs/moving-uniad
```

Open `outputs/moving-uniad/run/turn-01/drive/` and play `video.mp4` alongside [`bev2d_simulation.mp4`](docs/RUN.md#read-the-synchronized-views). The scene check records the van’s motion separately from the driving policy’s outcome.

[Try VAD](docs/RUN.md#evaluate-a-van-scene) · [Plan with Qwen3-VL-32B](docs/RUN.md#qwen3-vl-32b) · [Plan with Astra](docs/RUN.md#astra)

## Bonus · Video refinement

Refine one object in a recorded front view. Each pair shows the **original on the left** and the **diffusion preview on the right**.

| Ambulance | Taxi |
| :---: | :---: |
| ![Ambulance before and after refinement](docs/media/refine-ambulance.gif) | ![Taxi before and after refinement](docs/media/refine-taxi.gif) |
| **Cargo van** | **Delivery van** |
| ![Yellow cargo van before and after refinement](docs/media/refine-cargo.gif) | ![White delivery van before and after refinement](docs/media/refine-van.gif) |

**Off by default.** After a drive, [extract a track, preview seven textures and export your choice](bonus/README.md) to `refined.mp4`. The policy sees the original frames.

## Asset collection

[![Rotating SAM 3D reconstructions from the LATTE collection](docs/media/gallery.gif)](https://zaiyihu.github.io/LATTE-ProjectPage/#assets)

The [cone, van and bench](examples/assets/catalog.json) ship with the code. The [private collection](docs/RUN.md#6-optional-full-bank) contains 600 reconstructions across 60 categories and a 96-object shortlist.

[Explore 60 objects in 360°](https://zaiyihu.github.io/LATTE-ProjectPage/#assets) · [Build an asset with IGAC](docs/IGAC.md)

## Citation

```bibtex
@inproceedings{hu2026latte,
  author    = {Hu, Zaiyi and Wu, Haifeng and Liao, Yiyi and Duan, Lixin and Li, Wen},
  title     = {{LATTE}: Language-Driven Construction of {3D} Driving Scenes
               for Closed-Loop {AD} Simulation},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia},
  year      = {2026},
  pages     = {3279--3288},
  doi       = {10.1145/3767308.3835614}
}
```

## Acknowledgments

Thanks to [HUGSIM](https://github.com/hyzhou404/HUGSIM) for the simulator and scene reconstructions, [SAM 3](https://github.com/facebookresearch/sam3) and [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) for asset creation, and [UniAD](https://github.com/OpenDriveLab/UniAD), [VAD](https://github.com/hustvl/VAD) and [VAD_SIM](https://github.com/hyzhou404/VAD_SIM) for the driving policies.

[MIT license for LATTE code](LICENSE) · [Software credits, Waymo attribution and asset terms](docs/THIRD_PARTY.md)

> <sub>We used GPT Astra to extract LATTE Core from the research code. Some implementation details may differ.</sub>
