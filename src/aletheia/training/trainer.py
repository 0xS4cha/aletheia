from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, cast

import torch
from monai.data import CacheDataset, DataLoader, decollate_batch
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric
from monai.transforms import Activations, AsDiscrete, Compose
from tqdm import tqdm

from ..io.dataset import build_items, split_items, task_dir
from ..model.unet import create_loss, create_unet_3d
from ..preprocess.transforms import train_transforms, val_transforms
from ..runtime import autocast, resolve_device, set_seed

logger = logging.getLogger(__name__)


def build_loaders(config: dict[str, Any]) -> tuple[DataLoader, DataLoader]:
    train_cfg, preprocess = config["train"], config["preprocess"]
    items = build_items(task_dir(config))
    train_items, val_items = split_items(items, int(train_cfg["val_count"]), int(train_cfg["seed"]))
    workers = int(train_cfg["num_workers"])
    train_ds = CacheDataset(train_items, transform=train_transforms(preprocess, train_cfg), num_workers=workers)
    val_ds = CacheDataset(val_items, transform=val_transforms(preprocess), num_workers=workers)
    pin = torch.cuda.is_available()
    return (
        DataLoader(
            train_ds, batch_size=int(train_cfg["batch_size"]), shuffle=True, num_workers=workers, pin_memory=pin
        ),
        DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=workers, pin_memory=pin),
    )


def _validate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    roi_size: tuple[int, ...],
    threshold: float,
) -> float:
    metric = DiceMetric(include_background=True, reduction="mean")
    post = Compose([Activations(sigmoid=True), AsDiscrete(threshold=threshold)])
    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc="Validation", leave=False):
            images, labels = batch["image"].to(device), batch["label"].to(device)
            with autocast(device):
                outputs = sliding_window_inference(images, roi_size=roi_size, sw_batch_size=1, predictor=model)
            metric(y_pred=[post(o) for o in decollate_batch(outputs)], y=decollate_batch(labels))
    score = float(cast(torch.Tensor, metric.aggregate()).item())
    metric.reset()
    return score


def train_model(config: dict[str, Any]) -> Path:
    train_cfg = config["train"]
    set_seed(int(train_cfg["seed"]))
    device = resolve_device(config.get("device", "auto"))
    logger.info("training on %s", device)
    train_loader, val_loader = build_loaders(config)

    model = create_unet_3d(config["model"]).to(device)
    loss_fn = create_loss()
    epochs = int(train_cfg["epochs"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    output_dir = Path(train_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = output_dir / "best_model.pt"
    best_dice, start_epoch = -1.0, 0

    if train_cfg.get("resume"):
        resume_path = Path(train_cfg["resume"])
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        best_dice = float(checkpoint.get("best_dice", best_dice))
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        logger.info("resumed from %s at epoch %d", resume_path, start_epoch + 1)

    if start_epoch >= epochs:
        logger.warning("training already completed for %d epochs", epochs)
        return best_path

    roi_size = tuple(train_cfg["patch_size"])
    threshold = float(train_cfg["threshold"])
    for epoch in range(start_epoch, epochs):
        model.train()
        total = 0.0
        progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}", leave=False)
        for batch in progress:
            inputs, labels = batch["image"].to(device), batch["label"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device):
                loss = loss_fn(model(inputs), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item()
            progress.set_postfix(loss=f"{loss.item():.4f}")
        scheduler.step()
        logger.info("epoch %d/%d train_loss=%.4f", epoch + 1, epochs, total / max(len(train_loader), 1))

        if (epoch + 1) % int(train_cfg["val_every"]):
            continue
        dice = _validate(model, val_loader, device, roi_size, threshold)
        logger.info("epoch %d/%d val_dice=%.4f", epoch + 1, epochs, dice)
        if dice > best_dice:
            best_dice = dice
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_dice": best_dice,
                    "epoch": epoch,
                    "model_config": config["model"],
                    "preprocess": config["preprocess"],
                },
                best_path,
            )
            logger.info("new best checkpoint %s (dice=%.4f)", best_path, best_dice)

    logger.info("training finished, best dice=%.4f", best_dice)
    return best_path
