from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from monai.data import decollate_batch
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric
from monai.transforms import Activations, AsDiscrete, Compose
from tqdm import tqdm

from .dataset import DatasetManager
from .model import create_loss, create_unet_3d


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


def train_model(config: TrainConfig) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = DatasetManager.get_dataloaders(
        data_root=config.data_root,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        val_count=config.val_count,
        patch_size=config.patch_size,
    )

    model = create_unet_3d().to(device)
    loss_fn = create_loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    dice_metric = DiceMetric(include_background=True, reduction="mean")
    post_transform = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.5)])

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = output_dir / "best_model.pt"
    best_metric = -1.0

    for epoch in range(config.epochs):
        model.train()
        epoch_loss = 0.0
        progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config.epochs}", leave=False)

        for batch in progress:
            inputs = batch["image"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad(set_to_none=True)
            
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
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
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    val_outputs = sliding_window_inference(
                        val_images,
                        roi_size=roi_size,
                        sw_batch_size=sw_batch_size,
                        predictor=model,
                    )
                val_outputs_list = [post_transform(o) for o in decollate_batch(val_outputs)]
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
                        "config": asdict(config),
                    },
                    best_model_path,
                )
                print(f"New best checkpoint: {best_model_path} (dice={best_metric:.4f})")

    print(f"Training finish. Best Dice={best_metric:.4f}")
    return best_model_path