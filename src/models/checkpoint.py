
import torch
from pathlib import Path


def save_checkpoint(
    model,
    optimizer,
    epoch,
    loss,
    path,
    val_recall=None
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "loss": loss,
        "val_recall": val_recall,
        "image_projection": model.image_projection.state_dict(),
        "text_projection": model.text_projection.state_dict(),
        "optimizer": optimizer.state_dict(),
        "residual": bool(getattr(model, "residual", False)),
    }

    torch.save(checkpoint, path)
    print(f"Checkpoint saved: {path}")


def load_checkpoint(model, path, optimizer=None, device=None):
    device = device or model.device_name

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=True
    )

    model.image_projection.load_state_dict(
        checkpoint["image_projection"]
    )
    model.text_projection.load_state_dict(
        checkpoint["text_projection"]
    )

    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])

    print(
        f"Loaded checkpoint from epoch {checkpoint['epoch']} "
        f"| Validation Recall@5: {checkpoint['val_recall']}"
    )

    return model, checkpoint
