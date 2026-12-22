<p align="center">
  <img src="docs/media/latte.png" width="300" alt="LATTE">
</p>

<p align="center">
  <strong>Language-Driven Construction of 3D Driving Scenes for Closed-Loop AD Simulation</strong><br>
  ACM Multimedia 2026
</p>

<p align="center">
  <a href="https://zaiyihu.github.io/LATTE-ProjectPage/"><img src="docs/media/project.svg" alt="Project page"></a>
  <a href="https://doi.org/10.1145/3767308.3835614"><img src="docs/media/paper.svg" alt="ACM paper"></a>
  <a href="https://huggingface.co/datasets/Zaiyi/LATTE-SAM3D-600"><img src="docs/media/assets.svg" alt="Asset collection"></a>
  <a href="#citation"><img src="docs/media/cite.svg" alt="BibTeX"></a>
</p>

**LATTE** turns a text prompt into a 3D driving scene. Three agents select objects and plan the layout. SCLO refines their poses, then UniAD or VAD drives through the scene in HUGSIM.

| Cone corridor | Curbside delivery |
| :---: | :---: |
| ![Two rows of cones form a winding lane](docs/media/corridor.png) | ![A van, cones and a bench line the right curb](docs/media/roadside.png) |
| *Create a winding lane with eight pairs of cones.* | *Park a van by the curb and leave room to pass.* |

## Quick start

**CPU demo** · Run these commands from the repository root in a fresh Python 3.11 or 3.12 environment.

```bash
python -m pip install -r requirements-cpu.txt
python -m scripts.install_sam3d_bank --verify-only
python -m agents.autoplan --out outputs/demo
```

Look for `replan_required` followed by `toy_pass`. In `outputs/demo/`, compare `turn-01/map.png` and `turn-03/map.png`.

**Closed-loop drive** · Follow the [Linux setup](docs/RUN.md) to replay the moving van example with UniAD.

> A delivery van ahead drives forward four metres, then stops in the lane.

```bash
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m scripts.reproduce --scene moving_van \
  --drive --policy uniad --ad-cuda "$POLICY_GPU" --out outputs/moving-uniad
```

In `outputs/moving-uniad/run/turn-01/drive/`, play `video.mp4` alongside `bev2d_simulation.mp4`.

For VAD, use `--policy vad --out outputs/moving-vad`. The setup guide also covers Qwen3-VL-32B and Astra.

## Bonus · Video refinement

Compare the original front view on the **left** with the diffusion preview on the **right**.

| Ambulance | Taxi |
| :---: | :---: |
| ![Ambulance before and after refinement](docs/media/refine-ambulance.gif) | ![Taxi before and after refinement](docs/media/refine-taxi.gif) |
| **Cargo van** | **Delivery van** |
| ![Yellow cargo van before and after refinement](docs/media/refine-cargo.gif) | ![White delivery van before and after refinement](docs/media/refine-van.gif) |

**Off by default.** After a drive, use the [refinement guide](bonus/README.md) to select an object, review seven textures and save a separate video.

## Asset collection

[![Rotating SAM 3D reconstructions from the LATTE collection](docs/media/gallery.gif)](https://zaiyihu.github.io/LATTE-ProjectPage/#assets)

The cone, van and bench come with the code. The full collection contains 600 assets across 60 categories, including 96 selected examples.

Select the gallery for 360° views, or [build an asset](docs/IGAC.md) from a photo with IGAC.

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

We thank the HUGSIM team for the simulator and scene reconstructions, and the teams behind SAM 3, SAM 3D Objects, UniAD, VAD and VAD_SIM.

LATTE code is licensed under MIT. See [third-party notices](docs/THIRD_PARTY.md) for software, data and asset terms.

> <sub>We used GPT Astra to extract LATTE Core from the research code. Some implementation details may differ.</sub>
