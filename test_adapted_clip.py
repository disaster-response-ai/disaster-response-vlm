
import torch

from src.models.adapted_clip import AdaptedCLIP
from src.models.loss import symmetric_info_nce


def main():

    model = AdaptedCLIP()

    device = model.device_name

    # Synthetic batch: 4 images and 4 corresponding captions
    images = torch.randn(4, 3, 224, 224).to(device)

    texts = [
        "a flooded street",
        "a collapsed building",
        "a wildfire",
        "a rescue operation"
    ]

    image_embeddings, text_embeddings = model(images, texts)

    loss = symmetric_info_nce(
        image_embeddings,
        text_embeddings
    )

    print("Device:", device)
    print("Image embeddings:", image_embeddings.shape)
    print("Text embeddings:", text_embeddings.shape)
    print("Loss:", loss.item())

    print("\nTrainable parameters:")

    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            print(name)

    print("\nFrozen CLIP parameters:", sum(
        p.numel() for p in model.clip.parameters()
        if not p.requires_grad
    ))


if __name__ == "__main__":
    main()
