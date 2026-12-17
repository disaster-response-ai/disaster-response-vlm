
import torch
import yaml

from pathlib import Path

from src.models.loss import symmetric_info_nce
from src.evaluation.metrics import retrieval_metrics
from src.models.checkpoint import save_checkpoint, load_checkpoint


def load_config(config_path="configs/config.yaml"):
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    return config


def train_one_epoch(
    model, dataloader, optimizer, device, temperature=0.07
):
    if len(dataloader) == 0:
        raise ValueError("Training DataLoader is empty.")

    model.train()
    total_loss = 0.0

    for images, texts in dataloader:
        images = images.to(device)

        optimizer.zero_grad()

        image_embeddings, text_embeddings = model(images, texts)

        loss = symmetric_info_nce(
            image_embeddings,
            text_embeddings,
            temperature=temperature
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


@torch.no_grad()
def validate(model, dataloader, device, top_k=(1, 5, 10)):
    if len(dataloader) == 0:
        raise ValueError("Validation DataLoader is empty.")

    model.eval()

    all_image_embeddings = []
    all_text_embeddings = []

    for images, texts in dataloader:
        images = images.to(device)

        image_embeddings = model.encode_image(images)
        text_embeddings = model.encode_text(texts)

        all_image_embeddings.append(image_embeddings)
        all_text_embeddings.append(text_embeddings)

    image_embeddings = torch.cat(all_image_embeddings, dim=0)
    text_embeddings = torch.cat(all_text_embeddings, dim=0)

    return retrieval_metrics(
        image_embeddings,
        text_embeddings,
        top_k=top_k
    )


def train(
    model,
    train_loader,
    val_loader,
    config_path="configs/config.yaml"
):
    # Load configuration
    config = load_config(config_path)

    training_config = config["training"]
    evaluation_config = config["evaluation"]
    paths_config = config["paths"]

    # Training parameters
    device = model.device_name

    epochs = training_config["epochs"]
    learning_rate = training_config["learning_rate"]
    temperature = training_config["temperature"]
    patience = training_config["patience"]
    weight_decay = training_config["weight_decay"]

    top_k = tuple(evaluation_config["top_k"])

    # Checkpoint path
    checkpoint_path = (
        Path(paths_config["checkpoint_dir"]) / "best_model.pt"
    )

    # Optimizer: only train projection heads
    optimizer = torch.optim.AdamW(
        [
            {"params": model.image_projection.parameters()},
            {"params": model.text_projection.parameters()}
        ],
        lr=learning_rate,
        weight_decay=weight_decay
    )

    best_recall = -1.0
    epochs_without_improvement = 0

    for epoch in range(epochs):

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            temperature
        )

        metrics = validate(
            model,
            val_loader,
            device,
            top_k=top_k
        )

        val_recall = metrics["recall@5"]

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"R@1: {metrics['recall@1']:.4f} | "
            f"R@5: {val_recall:.4f} | "
            f"R@10: {metrics['recall@10']:.4f}"
        )

        # Save the best checkpoint based on validation Recall@5
        if val_recall > best_recall:

            best_recall = val_recall
            epochs_without_improvement = 0

            save_checkpoint(
                model,
                optimizer,
                epoch + 1,
                train_loss,
                checkpoint_path,
                val_recall=val_recall
            )

            print("Best checkpoint saved.")

        else:
            epochs_without_improvement += 1

            print(
                f"No improvement: "
                f"{epochs_without_improvement}/{patience}"
            )

        # Early stopping
        if epochs_without_improvement >= patience:
            print("Early stopping triggered.")
            break

    # Restore the best validation checkpoint
    model, best_checkpoint = load_checkpoint(
        model,
        checkpoint_path,
        device=device
    )

    print(
        f"Training complete. Best Recall@5: "
        f"{best_checkpoint['val_recall']:.4f}"
    )

    return model
