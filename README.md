# Aletheia

Medical imaging segmentation using deep learning and 3D visualization.

## Authors

- [@0xS4cha](https://github.com/0xS4cha)

## Result
![Result](result1.png)
![Result](result2.png)


## Description

This project is a Python application focused on understanding and implementing deep learning architectures for 3D medical image segmentation. It uses PyTorch and MONAI to handle volumetric data, particularly the Medical Segmentation Decathlon (MSD) Brain Tumour dataset. It has been created to explore computer vision, data pipelines, model training, and 3D visualization using PyVista.

```mermaid
graph TD
    %% Styles
    classDef config fill:#BBDEFB,stroke:#1565C0,stroke-width:2px,color:black;
    classDef algo fill:#C8E6C9,stroke:#2E7D32,stroke-width:2px,color:black;
    classDef graphics fill:#FFF9C4,stroke:#FBC02D,stroke-width:2px,color:black;
    classDef utils fill:#E1BEE7,stroke:#6A1B9A,stroke-width:2px,color:black;

    %% Nodes
    CLI["Command Line Interface<br/>Fire CLI"]:::config
    Dataset["DatasetManager<br/>MONAI Data Pipeline"]:::utils
    
    Train["Training Pipeline<br/>PyTorch Model"]:::algo
    Predict["Inference Pipeline<br/>Segmentation Output"]:::algo
    
    Dimensions["3D Visualizer<br/>PyVista Engine"]:::graphics

    %% Connections
    CLI -->|download| Dataset
    CLI -->|train| Train
    CLI -->|predict| Predict
    CLI -->|dimension_*| Dimensions
    
    Dataset -->|Dataloaders| Train
    Train -->|Weights| Predict
    Predict -->|NIfTI files| Dimensions
    Dataset -->|NIfTI files| Dimensions
```

## Instruction

Aletheia is managed using standard Python packaging tools like `uv`. You can install the dependencies and set up the environment easily.

Install the project dependencies:

```bash
uv sync
```

## Usage

Aletheia uses Python's `fire` library to provide a clean and intuitive Command Line Interface (CLI).

### Command Line Interface

You can interact with the main script to download data, train the model, run predictions, and visualize results.

**1. Download the Dataset**
Download the MSD Task01 Brain Tumour dataset:
```bash
uv run python3 -m src download --data_root="data"
```

**2. Train the Model**
Train the deep learning model on the downloaded dataset:
```bash
uv run python3 -m src train --data_root="data" --epochs=10 --batch_size=1 --seed=42
```

Resume a previous run from a checkpoint:
```bash
uv run python3 -m src train --resume_from="outputs/run1/best_model.pt"
```

**3. Run Inference (Predict)**
Run a segmentation prediction on a specific NIfTI image using a trained model checkpoint:
```bash
uv run python3 -m src predict --checkpoint="outputs/run1/best_model.pt" --input_path="data/Task01_BrainTumour/imagesTr/BRATS_001.nii.gz"
```

**4. Visualize Data (3D PyVista)**
Visualize the raw NIfTI files or the segmentation predictions in 3D:
```bash
# Visualize a NIfTI file
uv run python3 -m src dimension_pyvista --path="data/Task01_BrainTumour/imagesTr/BRATS_001.nii.gz"

# Visualize a prediction overlay
uv run python3 -m src dimension_pred --image_path="data/Task01_BrainTumour/imagesTr/BRATS_001.nii.gz" --pred_dir="outputs/preds"

# Visualize a prediction overlay with the ground truth mask
uv run python3 -m src dimension_pred --image_path="data/Task01_BrainTumour/imagesTr/BRATS_001.nii.gz" --pred_dir="outputs/preds" --label_dir="data/Task01_BrainTumour/labelsTr"
```

## Algorithms

### Deep Learning Segmentation

The project implements an end-to-end deep learning pipeline for 3D medical imaging:
- **Data Transforms**: Utilizes MONAI for robust data augmentation (random cropping, flipping, intensity scaling) and preprocessing (orientation, spacing).
- **Architecture**: Employs state-of-the-art volumetric segmentation architectures to process `.nii.gz` files.
- **Sliding Window Inference**: Handles large 3D volumes efficiently during prediction by using a sliding window approach to avoid memory bottlenecks.

### 3D Visualization

The `Dimensions` module provides an interactive 3D rendering engine using PyVista:
- **Volume Rendering**: Visualizes complex NIfTI volumes in 3D space.
- **Prediction Overlay**: Superimposes segmentation masks over anatomical scans to qualitatively evaluate model performance.

```mermaid
timeline
    title Execution Flow
    Phase 1 : Data Preparation
            : Download & Extract
            : MONAI Caching & Transforms
    Phase 2 : Model Training
            : Epoch Iterations
            : Validation & Checkpointing
    Phase 3 : Inference
            : Sliding Window Prediction
            : NIfTI Export
    Phase 4 : Visualization
            : PyVista Mesh Rendering
            : Interactive UI
```

## Project Structure

```
│  pyproject.toml   # Project configuration and dependencies
│  uv.lock          # Dependency lockfile
└  src/
   ├── __main__.py  # CLI Entry point (Fire)
   ├── dataset.py   # DatasetManager and MONAI transforms
   ├── train.py     # Training loop and validation logic
   ├── predict.py   # Inference and sliding window logic
   ├── dimensions.py# PyVista 3D visualization engine
   └── model.py     # Deep learning architecture definition
```

## Resources

- [PyTorch](https://pytorch.org/) — Deep learning framework
- [MONAI](https://monai.io/) — Medical Open Network for AI
- [PyVista](https://docs.pyvista.org/) — 3D plotting and mesh analysis
- [Medical Segmentation Decathlon](http://medicaldecathlon.com/) — Brain Tumour dataset

## Disclaimer

⚠️ IMPORTANT — Educational use only:
- Do not copy this code for assessed work in 42 or other courses.
- Use this repository for study and reference only.

## Feedback

If you have feedback, open an issue or contact the author.
