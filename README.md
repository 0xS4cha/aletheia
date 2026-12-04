# Aletheia

Brain tumour MRI segmentation with a 3D UNet and interactive 3D visualization.

## Result

![Result](assets/result1.png)
![Result](assets/result2.png)

## Description

Aletheia is a Python application to understand and implement deep learning architectures for 3D medical image segmentation. It uses PyTorch and MONAI to train a 3D UNet on the [Medical Segmentation Decathlon](http://medicaldecathlon.com/) Task01 Brain Tumour dataset (BraTS, 4 MRI modalities), predicts the three tumour sub-regions (Tumor Core, Whole Tumor, Enhancing Tumor) and renders them in 3D with PyVista.

```mermaid
graph TD
    classDef config fill:#BBDEFB,stroke:#1565C0,stroke-width:2px,color:black;
    classDef algo fill:#C8E6C9,stroke:#2E7D32,stroke-width:2px,color:black;
    classDef graphics fill:#FFF9C4,stroke:#FBC02D,stroke-width:2px,color:black;
    classDef utils fill:#E1BEE7,stroke:#6A1B9A,stroke-width:2px,color:black;

    CLI["aletheia CLI<br/>argparse"]:::config
    Config["config/default.yaml"]:::config
    Dataset["io.dataset<br/>download, items, split"]:::utils
    Transforms["preprocess.transforms<br/>shared MONAI pipelines"]:::utils
    Train["training.trainer<br/>3D UNet + DiceCE"]:::algo
    Predict["inference.predict<br/>sliding window + inverse transforms"]:::algo
    Viewers["visualization<br/>slices, volume, prediction"]:::graphics

    Config --> CLI
    CLI -->|download| Dataset
    CLI -->|train| Train
    CLI -->|predict| Predict
    CLI -->|view, view-3d, view-pred| Viewers
    Dataset --> Train
    Transforms --> Train
    Transforms --> Predict
    Train -->|best_model.pt| Predict
    Predict -->|NIfTI masks| Viewers
```

## Instruction

### Prerequisites

- Python `>= 3.10`
- [`uv`](https://docs.astral.sh/uv/getting-started/installation/)
- Optional: a CUDA GPU, training on CPU is very slow
- About 7 GB of disk space for the dataset

### 1. Installation with uv

```bash
git clone https://github.com/0xS4cha/aletheia.git
cd aletheia
make install
```

### 2. Verify the Test Suite

```bash
make test
make lint
```

### 3. Docker Support

```bash
make docker-build
make docker-run
```

`docker-run` mounts `data/` and runs a prediction with `data/checkpoints/best_model.pt`.

## Usage

```bash
uv run aletheia [command] [options]
```

| Command | Description |
|---|---|
| `download` | Download and extract the MSD Task01 Brain Tumour dataset into `data/` |
| `train` | Train the 3D UNet, keep the best checkpoint in `data/checkpoints/best_model.pt` |
| `predict` | Segment a case or a folder, write one mask per region in `data/outputs/preds/` |
| `view` | Browse axial slices of a NIfTI file or folder |
| `view-3d` | 3D volume rendering with opacity and iso-surface sliders |
| `view-pred` | 3D overlay of the predicted masks, with the ground truth and volumes in mL |

Every command accepts `--config`, `-v` and `-q`. Command line options override the YAML values.

### 1. Download the Dataset

```bash
make download
```

### 2. Train the Model

```bash
make train
uv run aletheia train --epochs 50 --learning-rate 2e-4 --device cuda
make resume
```

### 3. Run Inference

```bash
make predict
uv run aletheia predict data/Task01_BrainTumour/imagesTs --threshold 0.4
```

### 4. Visualize

```bash
make view
make view-3d
make view-pred CASE=BRATS_042
```

### 5. Configuration File

All settings are in `config/default.yaml`:

```yaml
device: auto
model:
  channels: [16, 32, 64, 128, 256]
  strides: [2, 2, 2, 2]
train:
  epochs: 10
  patch_size: [96, 96, 96]
  val_count: 8
predict:
  threshold: 0.5
  roi_size: [96, 96, 96]
labels:
  tc: { name: Tumor Core, color: red }
  wt: { name: Whole Tumor, color: green }
  et: { name: Enhancing Tumor, color: blue }
```

## Algorithms

### 1. Preprocessing

Training, validation and inference share the same spatial pipeline (`preprocess/transforms.py`): RAS reorientation, 1 mm isotropic resampling and channel-wise z-score normalization on non-zero voxels. BraTS labels are converted into three overlapping channels (TC, WT, ET). Training adds positive/negative patch sampling, random flips and intensity jitter.

### 2. Model

A MONAI residual 3D UNet with 4 input channels (FLAIR, T1, T1gd, T2) and 3 sigmoid outputs, trained with Dice + cross-entropy loss, AdamW, cosine annealing and mixed precision on CUDA. The train/validation split is shuffled with the configured seed.

### 3. Inference

Volumes are segmented with sliding window inference. The predictions are mapped back to the original image space with MONAI inverse transforms, then thresholded and saved as NIfTI with the source affine.

### 4. Visualization

PyVista renders the MRI volume, orthogonal slices and smoothed iso-surfaces of each predicted region. Region volumes are computed from the voxel spacing.

## Project Structure

```
aletheia/
├── assets/                  # Result screenshots
├── config/
│   └── default.yaml         # Dataset, model, training, inference and display settings
├── data/
│   ├── Task01_BrainTumour/  # Downloaded dataset
│   ├── checkpoints/         # Trained models
│   └── outputs/preds/       # Predicted masks
├── src/
│   └── aletheia/
│       ├── __main__.py      # CLI entry point (argparse)
│       ├── config.py        # YAML loader and overrides
│       ├── log.py           # Colored logging
│       ├── runtime.py       # Device selection, seeding, autocast
│       ├── io/
│       │   ├── dataset.py   # Download, training items, seeded split
│       │   └── volume.py    # NIfTI listing, BraTS case grouping, loading
│       ├── model/
│       │   ├── labels.py    # Tumour regions and colors
│       │   └── unet.py      # 3D UNet and loss
│       ├── preprocess/
│       │   └── transforms.py
│       ├── training/
│       │   └── trainer.py   # Training loop, validation, checkpoints
│       ├── inference/
│       │   └── predict.py   # Sliding window prediction and NIfTI export
│       └── visualization/
│           ├── common.py    # PyVista grids and surfaces
│           ├── slices.py    # Matplotlib slice browser
│           ├── volume.py    # 3D volume viewer
│           └── prediction.py
├── tests/                   # Pytest suite
├── Dockerfile
├── Makefile
├── pyproject.toml
└── uv.lock
```

## Resources

- [PyTorch](https://pytorch.org/) — Deep learning framework
- [MONAI](https://monai.io/) — Medical Open Network for AI
- [PyVista](https://docs.pyvista.org/) — 3D plotting and mesh analysis
- [Medical Segmentation Decathlon](http://medicaldecathlon.com/) — Brain Tumour dataset
- [BraTS](https://www.synapse.org/brats) — Brain Tumor Segmentation challenge
- [uv](https://docs.astral.sh/uv/) — Python package and project manager

## Disclaimer

⚠️ IMPORTANT — Educational use only:
- Aletheia is a study project. It is not a medical device and must not be used for diagnosis, treatment or any clinical decision.
- Predicted masks and volumes are not validated and can be wrong.

## Feedback

If you have feedback, open an issue on [GitHub](https://github.com/0xS4cha/aletheia/issues).
