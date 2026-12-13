"""Train a lightweight real-versus-AI-image classifier."""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn, optim
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ai_image_detector.config import load_config
from ai_image_detector.data import are_binary_real_fake_classes, build_loader
from ai_image_detector.model import create_model


def choose_device(value: str) -> torch.device:
    return torch.device("cuda" if value == "auto" and torch.cuda.is_available() else "cpu" if value == "auto" else value)


@torch.no_grad()
def validate(model, loader, criterion, device, mixed_precision=False):
    model.eval()
    loss_total, labels, predictions = 0.0, [], []
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        with torch.autocast(device_type=device.type, enabled=mixed_precision):
            logits = model(images)
            loss = criterion(logits, targets)
        loss_total += loss.item() * len(targets)
        labels.extend(targets.cpu().tolist())
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
    return loss_total / len(loader.dataset), accuracy_score(labels, predictions), f1_score(labels, predictions, pos_label=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to experiment YAML")
    args = parser.parse_args()
    config = load_config(args.config)
    seed = config["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    data_cfg, model_cfg, train_cfg = config["data"], config["model"], config["training"]
    device = choose_device(train_cfg["device"])
    mixed_precision = bool(train_cfg.get("mixed_precision", False) and device.type == "cuda")
    accumulation_steps = max(1, int(train_cfg.get("gradient_accumulation_steps", 1)))
    preprocessing = data_cfg.get("preprocessing", "standard")
    required_folders = [
        Path(data_cfg[split]) / label
        for split in ("train_dir", "val_dir")
        for label in ("fake", "real")
    ]
    missing = [str(folder) for folder in required_folders if not folder.is_dir()]
    if missing:
        raise SystemExit(
            "Required prepared dataset folders are missing:\n- " + "\n- ".join(missing)
            + "\nFor GenImage, download the generator manually, then run scripts/prepare_genimage.py."
        )
    train_loader, classes = build_loader(data_cfg["train_dir"], data_cfg["batch_size"], data_cfg["image_size"], data_cfg["num_workers"], True, train_cfg.get("augment", False), preprocessing)
    val_loader, val_classes = build_loader(data_cfg["val_dir"], data_cfg["batch_size"], data_cfg["image_size"], data_cfg["num_workers"], preprocessing=preprocessing)
    if not are_binary_real_fake_classes(classes) or val_classes != classes:
        raise ValueError("Each split must contain matching fake/real class folders (case-insensitive).")

    model = create_model(**model_cfg).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=train_cfg["learning_rate"], weight_decay=train_cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=mixed_precision)
    output_dir = Path(config["output_dir"]); output_dir.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    history = []

    for epoch in range(1, train_cfg["epochs"] + 1):
        model.train(); running_loss = 0.0; optimizer.zero_grad(set_to_none=True)
        for step, (images, targets) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}/{train_cfg['epochs']}"), start=1):
            images, targets = images.to(device), targets.to(device)
            with torch.autocast(device_type=device.type, enabled=mixed_precision):
                loss = criterion(model(images), targets)
            scaler.scale(loss / accumulation_steps).backward()
            if step % accumulation_steps == 0 or step == len(train_loader):
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
            running_loss += loss.item() * len(targets)
        val_loss, val_accuracy, val_f1 = validate(model, val_loader, criterion, device, mixed_precision)
        metrics = {"epoch": epoch, "train_loss": running_loss / len(train_loader.dataset), "val_loss": val_loss, "val_accuracy": val_accuracy, "val_f1_fake": val_f1}
        history.append(metrics)
        print(metrics)
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({"model_state": model.state_dict(), "architecture": model_cfg["architecture"], "dropout": model_cfg["dropout"], "classes": classes, "image_size": data_cfg["image_size"], "crop_size": data_cfg["image_size"], "preprocessing": preprocessing, "experiment_name": config.get("experiment_name", "unnamed"), "training_config": config}, output_dir / "best_model.pt")

    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Saved best model to {output_dir / 'best_model.pt'}")


if __name__ == "__main__":
    main()
