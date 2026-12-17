
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.train import train
from src.models.adapted_clip import AdaptedCLIP


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    # Create a small synthetic dataset
    images = torch.randn(16, 3, 224, 224)
    texts = [f"disaster image description {i}" for i in range(16)]

    dataset = list(zip(images, texts))

    train_loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True
    )

    val_loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False
    )

    # Initialize model
    model = AdaptedCLIP(device=device)

    # Run training using the project configuration
    trained_model = train(
        model,
        train_loader,
        val_loader
    )

    print("Training test completed successfully!")


if __name__ == "__main__":
    main()
