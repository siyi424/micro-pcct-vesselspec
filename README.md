# micro-pcct-vesselspec

Code for **VesselSpec**: whole-brain vessel segmentation in mouse micro-PCCT
(spectral photon-counting CT), built by fine-tuning the
[vesselFM](https://huggingface.co/bwittmann/vesselFM) foundation model on
multi-channel PCCT decomposition maps (total / iodine / calcium).

This repository accompanies a submission to **Medical Image Analysis (MedIA)**.

> **📌 Status: Under review!**

The dataset and annotation release is scheduled for public availability on
[Zenodo](https://zenodo.org/) by **September 2026**. The permanent Zenodo record
will be added here as soon as it is published; until then, please do not treat
this repository as a redistribution of the raw or annotated dataset.

Repository: <https://github.com/siyi424/micro-pcct-vesselspec>

> **Note:** the skeleton-based quantitative analysis pipeline (SDF surface
> reconstruction, wavefront skeletonization, morphometric metrics) is included in
> `quantification/`, and the 3D-XDoG vessel-enhancement core is included in
> `annotation/`. The OGMC topology-completion step is a re-implementation of
> Zhu et al. (Biomedical Signal Processing and Control, 2025) and is **not
> redistributed** here; the original authors have not released code either.
> The algorithm is fully specified (equations and parameters) in the
> associated manuscript.

## Features

- **PreSeg**: 2.5D pre-segmentation for brain ROI extraction (`preseg/`)
- **VesselSpec training & inference**: vesselFM fine-tuning with 1/2/3-channel
  PCCT inputs, full-shot / few-shot (1–100 shot) / LOAO protocols
  (`vesselfm/` + `scripts/`)
- **Evaluation**: Dice, clDice, TubeDice and peri-skull (skull-adjacent ROI)
  metrics (`scripts/calc_metrics_with_cldice.py`, `scripts/calc_tubedice.py`,
  `scripts/calc_skull_metrics.py`)
- **Failure analysis & plotting**: failure-case figures and metric plots
  (`scripts/make_failure_figure.py`, `scripts/plot_metrics.py`)
- **Skeletonization & quantification**: SDF surface reconstruction, wavefront
  skeleton extraction, and morphometric metric computation
  (`quantification/run_wavefront_pipeline.py`)

## Repository layout

```
micro-pcct-vesselspec/
├── annotation/    # 3D-XDoG vessel-enhancement implementation
├── checkpoints/   # download instructions (weights are ignored by Git)
├── preseg/        # PreSeg 2.5D ROI extraction
├── quantification/ # wavefront skeletonization and morphometric analysis
├── scripts/       # training / inference / evaluation / data utilities
├── vesselfm/      # vesselFM fork with PCCT fine-tuning configs (GPLv3)
├── download_checkpoints.sh
└── LICENSE        # GPLv3
```

## Installation

Python **3.10** is recommended.

```bash
# core deep-learning stack (see vesselfm/requirements.txt for pinned versions)
pip install torch==2.5.1 monai==1.3.2 lightning==2.4.0 hydra-core==1.3.2 \
            nnunetv2 scikit-image scikit-learn SimpleITK nibabel \
            numpy matplotlib tqdm tensorboard huggingface_hub

# install the vesselFM package
cd vesselfm && pip install -e .

# PreSeg dependencies (only needed for ROI extraction)
pip install -r preseg/requirements.txt   # adds segmentation-models-pytorch, albumentations, timm, ...
```

A CUDA-capable GPU with ≥40 GB memory (e.g. A100) is recommended for training on
128³ patches with batch size 8.

## Quick start

### 0. Obtain checkpoints

The VesselSpec release checkpoints are provided as a Baidu Netdisk archive:

- **Archive:** `micro-pcct-vesselspec-checkpoints`
- **Link:** <https://pan.baidu.com/s/1CixI0yT_RJf-FjJ1WA0BIQ?pwd=myvr>
- **Extraction code:** `myvr`

Download and extract the archive locally, then place its files in
`./checkpoints/`. Run `./download_checkpoints.sh` afterwards to verify that the
expected files are present. This repository does **not** upload or require a
separate Hugging Face repository for the VesselSpec checkpoints.

The original vesselFM base weights remain subject to the upstream project's
distribution terms. If a run needs them, obtain them from the
[upstream vesselFM release](https://huggingface.co/bwittmann/vesselFM) as
described by that project.

See the [Checkpoints](#checkpoints) section below.

### 1. Prepare data (nnU-Net-style layout)

Organize inference data as nnU-Net-style case folders — one folder per animal with
the PCCT channel maps, plus a parallel masks folder:

```
data/
├── images_3ch/
│   ├── mouse_01/
│   │   ├── total.nii.gz
│   │   ├── iodine.nii.gz
│   │   └── calcium.nii.gz
│   └── ...
└── masks/
    ├── mouse_01.nii.gz
    └── ...
```

For training, convert volumes to 128×128×128 `.npy` patches with
`scripts/build_dataset_v2.py` (see `scripts/README.md`; `scripts/npy_to_nnunet.py`
converts between the npy patch format and nnU-Net-style NIfTI layout).

### 2. Fine-tune (VesselSpec-3ch, main model)

```bash
cd vesselfm
python vesselfm/seg/finetune_pcct.py --config-name=ft_fullvessel_v2_3ch_3ep
```

Configs for all ablations (1ch/2ch, scratch, few-shot, LOAO) live in
`vesselfm/vesselfm/seg/configs/`.

### 3. Inference + Dice/clDice metrics

```bash
python scripts/infer_and_metrics_multichannel.py \
    --data_type fullvessel --shot full --num_channels 3 \
    --images_dir data/images_3ch \
    --masks_dir  data/masks \
    --ckpt       checkpoints/vesselspec_3ch_3ep_best.ckpt \
    --output_dir outputs/pred_3ch
```

### 4. TubeDice

```bash
python scripts/calc_tubedice.py \
    --pred_dir outputs/pred_3ch \
    --gt_dir   data/masks \
    --output   outputs/tubedice.json
```

Peri-skull ROI metrics: `scripts/calc_skull_metrics.py`; batch driver:
`scripts/run_skull_metrics_batch.py`.

## Checkpoints

The Baidu archive contains the release weights (34 `.ckpt` files plus the
PreSeg/nnU-Net `.pth` files) and a manifest. Keep these files outside GitHub;
the repository's `.gitignore` excludes `checkpoints/` to prevent accidental
large-file commits.

## License

- **Code**: [GPLv3](LICENSE) (this repository contains code derived from
  vesselFM, which is GPLv3).
- **Weights**: the fine-tuned checkpoints inherit vesselFM's
  **[Open RAIL++-M](https://huggingface.co/bwittmann/vesselFM) license —
  research and non-commercial use only**. Base weights:
  https://huggingface.co/bwittmann/vesselFM

## Citation

If you use this code or the checkpoints, please cite:

```bibtex
@article{vesselspec_media,
  title   = {VesselSpec: whole-brain vessel segmentation in mouse micro-PCCT},
  journal = {Medical Image Analysis},
  note    = {under review},
  year    = {2026}
}
```

Please also cite the original vesselFM paper (Wittmann et al.). The Zenodo DOI
for the dataset will be added after the public release.
