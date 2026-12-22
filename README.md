<p align="center">
  <a href="https://zaiyihu.github.io/LATTE-ProjectPage/"><img src="docs/media/latte.png" width="310" alt="LATTE"></a>
</p>

<p align="center">
  <strong>Language-Driven Construction of 3D Driving Scenes for Closed-Loop AD Simulation</strong><br>
  ACM Multimedia 2026
</p>

<p align="center">
  <a href="https://zaiyihu.github.io/LATTE-ProjectPage/"><img src="docs/media/project.svg" alt="Project page"></a>
  <a href="https://doi.org/10.1145/3767308.3835614"><img src="docs/media/paper.svg" alt="ACM paper"></a>
  <a href="https://huggingface.co/datasets/Zaiyi/LATTE-SAM3D-600"><img src="docs/media/assets.svg" alt="600 assets on Hugging Face"></a>
  <a href="#citation"><img src="docs/media/cite.svg" alt="BibTeX"></a>
</p>

LATTE turns a text prompt into a 3D driving scene. It places objects on a reconstructed street, checks the layout and tests it in closed-loop simulation.

**LATTE Core v4.4** · [Three-agent workflow](docs/METHODS.md) · [Build an asset](docs/IGAC.md) · [Optimize a layout](docs/METHODS.md#run-sclo-on-cpu) · [Drive on Linux](docs/RUN.md) · [Validation](docs/VALIDATION.md)

The Manager parses the request, the Scene Editor resolves assets and the Layout Agent proposes poses. SCLO refines the layout before simulation. Replay saved decisions locally or use [Qwen3-VL-32B](docs/RUN.md#qwen3-vl-32b) or [Astra](docs/RUN.md#astra) for new prompts. [Choose a Waymo road](docs/RUN.md#choose-a-waymo-road) by ID or scenario file.

## One street, two drives

| [Cone corridor](examples/corridor_review.json) | [Curbside delivery](examples/roadside_review.json) |
| :--- | :--- |
| ![Two rows of cones curve along the street](docs/media/corridor.png) | ![A delivery van, cones and a bench line the right curb](docs/media/roadside.png) |
| Create a winding lane with eight pairs of cones. | Park a van by the curb and leave room to pass. |

Both examples use fixed object poses. UniAD and iLQR compute the trajectory as the car moves.

**[Try a moving van](docs/RUN.md#evaluate-a-van-scene)** · A delivery van drives four metres ahead and stops in the lane. Replay it with UniAD or VAD. [Visual review](docs/RUN.md#how-the-loop-works) checks the front of the model, previews the motion and compares the drive with the prompt. SCLO preserves the requested travel direction.

## Asset collection

[![Twelve rotating SAM 3D reconstructions, including a van, bench, hydrant, forklift and signal](docs/media/gallery.gif)](https://zaiyihu.github.io/LATTE-ProjectPage/#assets)

**96 selected objects across 21 categories** · [Browse the shortlist](https://huggingface.co/datasets/Zaiyi/LATTE-SAM3D-600/blob/main/resources/SAM3D_600/curated.csv) · [Drive through a work zone](docs/RUN.md#replay-a-work-zone-from-the-shortlist)

The complete archive preserves 600 Gaussian assets across 60 categories, including partial and misclassified reconstructions. The gallery samples the archive at individual scales. The two drives together use the bundled [cone, van and bench](examples/assets/catalog.json).

[Explore 60 objects in 360°](https://zaiyihu.github.io/LATTE-ProjectPage/#assets) · [Get the dataset on Hugging Face](https://huggingface.co/datasets/Zaiyi/LATTE-SAM3D-600) · [Full collection setup](docs/RUN.md#6-optional-full-bank)

[Read the closed-loop checks](docs/VALIDATION.md) for the tested layouts, collision recovery and geometry changes.

## Quick start

**CPU demo** · Use Python 3.11 or 3.12 in a fresh environment. The planner moves a van out of the way on its second attempt. Look for `replan_required` followed by `toy_pass`.

```bash
python -m pip install -r requirements-cpu.txt
python -m scripts.install_sam3d_bank --verify-only
python -m agents.autoplan --out outputs/demo
```

**Try the optimizer** · [Run the four-cone example on CPU](docs/METHODS.md#run-sclo-on-cpu). Start with two overlapping cones, inspect the corrected footprints and compare the costs in `sclo.json`.

**Closed-loop drives** · Follow the [Linux GPU setup](docs/RUN.md) for the Waymo reconstruction and your chosen policy. Run the moving van with UniAD or replace `uniad` with `vad`. To change roads, add `--waymo-scene 881121006469` after installing that reconstruction. Omit the flag for the original road.

```bash
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m scripts.reproduce --scene moving_van \
  --drive --policy uniad --ad-cuda "$POLICY_GPU" --out outputs/moving-uniad
```

Open `outputs/moving-uniad/run/turn-01/scene_check.json`. In the same turn folder, play `drive/video.mp4` and [`drive/bev2d_simulation.mp4`](docs/RUN.md#read-the-synchronized-views) side by side. Red points mark vehicles in the reconstruction. `scene_evaluated` means the policy reached a terminal event. A collision is a recorded outcome and leaves the requested scene intact.

For the two passage tests shown above, use UniAD.

```bash
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m scripts.reproduce \
  --scene corridor --drive --ad-cuda "$POLICY_GPU" --out outputs/corridor
CUDA_VISIBLE_DEVICES="$SIM_GPU" python -m scripts.reproduce \
  --scene roadside --drive --ad-cuda "$POLICY_GPU" --out outputs/roadside
```

Look for `drive_pass` and open `run/turn-01/drive/video.mp4` inside each output folder.

[Preview on one GPU](docs/RUN.md#3-replay-the-bundled-examples) · [Test collision recovery](docs/RUN.md#4-test-collision-recovery) · [Use Qwen3-VL-32B](docs/RUN.md#qwen3-vl-32b) · [Use Astra](docs/RUN.md#astra)

**[Bonus · Refine a recorded drive](bonus/README.md)** · Review seven diffusion edits of one object and export a separate front-camera video.

## Citation

If you use LATTE in your research, please cite our [ACM Multimedia paper](https://doi.org/10.1145/3767308.3835614).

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

## License

The [MIT license](LICENSE) covers original LATTE code. [Third-party notices and asset terms](docs/THIRD_PARTY.md) apply separately.

## Acknowledgments

We thank the [SAM 3](https://github.com/facebookresearch/sam3) and [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) teams for the asset tools, the [HUGSIM](https://github.com/hyzhou404/HUGSIM) team for open-sourcing the simulator and scene reconstructions that power LATTE’s closed-loop drives. We also thank the [UniAD](https://github.com/OpenDriveLab/UniAD) team for the driving policy.

Thanks also to the [VAD authors](https://github.com/hustvl/VAD) and the [VAD_SIM maintainers](https://github.com/hyzhou404/VAD_SIM) for the second driving policy.

[HUGSIM license](licenses/HUGSIM.txt) · [Apache 2.0](licenses/UniAD.txt) · [Data and software credits](docs/THIRD_PARTY.md)

> <sub>We used GPT Astra to extract this code from the original LATTE source, so some implementation details may differ.</sub>
