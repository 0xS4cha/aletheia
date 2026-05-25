from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import random

import numpy as np
import torch
from monai.data import decollate_batch
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric
from monai.transforms import Activations, AsDiscrete, Compose
from tqdm import tqdm

from .dataset import DatasetManager
from .model import LossConfig, UNetConfig, create_loss, create_unet_3d


@dataclass(slots=True)
class TrainConfig:
    data_root: str = "data"
    output_dir: str = "outputs"
    epochs: int = 10
    batch_size: int = 1
    learning_rate: float = 1e-4
    num_workers: int = 2
    val_count: int = 8
    val_every: int = 1
    patch_size: tuple[int, int, int] = (96, 96, 96)
    seed: int = 42
    resume_from: str = ""
    in_channels: int = 4
    out_channels: int = 3
    channels: tuple[int, ...] = (16, 32, 64, 128, 256)
    strides: tuple[int, ...] = (2, 2, 2, 2)
    num_res_units: int = 2
    loss_sigmoid: bool = True
    loss_softmax: bool = False


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_model(config: TrainConfig) -> Path:
    _set_seed(config.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = DatasetManager.get_dataloaders(
        data_root=config.data_root,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        val_count=config.val_count,
        patch_size=config.patch_size,
    )

    model_config = UNetConfig(
        in_channels=config.in_channels,
        out_channels=config.out_channels,
        channels=config.channels,
        strides=config.strides,
        num_res_units=config.num_res_units,
    )
    loss_config = LossConfig(
        sigmoid=config.loss_sigmoid,
        softmax=config.loss_softmax,
    )

    model = create_unet_3d(model_config).to(device)
    loss_fn = create_loss(loss_config)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=1e-5,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.epochs,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    dice_metric = DiceMetric(include_background=True, reduction="mean")
    post_transform = Compose(
        [Activations(sigmoid=True), AsDiscrete(threshold=0.5)]
    )

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = output_dir / "best_model.pt"
    best_metric = -1.0
    start_epoch = 0

    if config.resume_from:
        resume_path = Path(config.resume_from)
        if not resume_path.exists():
            raise ValueError(f"Resume checkpoint not found: {resume_path}")

        checkpoint = torch.load(resume_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        best_metric = float(checkpoint.get("best_dice", best_metric))
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        print(f"Resumed from {resume_path} at epoch {start_epoch}")

    if start_epoch >= config.epochs:
        print("Training already completed for the requested number of epochs.")
        return best_model_path

    for epoch in range(start_epoch, config.epochs):
        model.train()
        epoch_loss = 0.0
        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{config.epochs}",
            leave=False,
        )

        for batch in progress:
            inputs = batch["image"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                enabled=device.type == "cuda",
            ):
                logits = model(inputs)
                loss = loss_fn(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            progress.set_postfix(loss=f"{loss.item():.4f}")

        avg_epoch_loss = epoch_loss / max(len(train_loader), 1)
        print(f"Epoch {epoch + 1}: train_loss={avg_epoch_loss:.4f}")
        scheduler.step()

        if (epoch + 1) % config.val_every != 0:
            continue

        model.eval()
        with torch.no_grad():
            for val_batch in tqdm(val_loader, desc="Validation", leave=False):
                val_images = val_batch["image"].to(device)
                val_labels = val_batch["label"].to(device)
                roi_size = config.patch_size
                sw_batch_size = 1
                with torch.autocast(
                    device_type=device.type,
                    enabled=device.type == "cuda",
                ):
                    val_outputs = sliding_window_inference(
                        val_images,
                        roi_size=roi_size,
                        sw_batch_size=sw_batch_size,
                        predictor=model,
                    )
                val_outputs_list = [
                    post_transform(o) for o in decollate_batch(val_outputs)
                ]
                val_labels_list = decollate_batch(val_labels)
                dice_metric(y_pred=val_outputs_list, y=val_labels_list)

            metric = float(dice_metric.aggregate().item())
            dice_metric.reset()
            print(f"Epoch {epoch + 1}: val_dice={metric:.4f}")

            if metric > best_metric:
                best_metric = metric
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "best_dice": best_metric,
                        "epoch": epoch,
                        "config": asdict(config),
                        "model_config": asdict(model_config),
                        "loss_config": asdict(loss_config),
                    },
                    best_model_path,
                )
                print(
                    f"New best checkpoint: {best_model_path} "
                    f"(dice={best_metric:.4f})"
                )

    print(f"Training finish. Best Dice={best_metric:.4f}")
    return best_model_path
