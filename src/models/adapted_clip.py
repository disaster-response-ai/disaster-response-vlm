
import torch
import torch.nn as nn
import torch.nn.functional as F
import open_clip


def make_head(projection_dim=512, residual=False):
    """Two-layer MLP head: Linear -> GELU -> Linear."""
    head = nn.Sequential(
        nn.Linear(512, 512),
        nn.GELU(),
        nn.Linear(512, projection_dim)
    )
    if residual:
        # Zero-init the last layer so the head starts as the identity
        # (output = CLIP embedding): training begins at the frozen
        # baseline and only learns a correction on top of it.
        nn.init.zeros_(head[2].weight)
        nn.init.zeros_(head[2].bias)
    return head


def apply_head(head, features, residual):
    projected = head(features)
    if residual:
        projected = features + projected
    return F.normalize(projected, dim=-1)


class AdaptedCLIP(nn.Module):

    def __init__(self, device=None, projection_dim=512, residual=False):

        super().__init__()

        self.device_name = device or (
            "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
        self.residual = residual

        # Load pretrained CLIP
        self.clip, _, self.preprocess = (
            open_clip.create_model_and_transforms(
                "ViT-B-32-quickgelu",
                pretrained="openai"
            )
        )

        self.tokenizer = open_clip.get_tokenizer(
            "ViT-B-32-quickgelu"
        )

        self.clip = self.clip.to(self.device_name)

        # Freeze the original CLIP encoders
        for param in self.clip.parameters():
            param.requires_grad = False

        self.clip.eval()

        # Trainable projection heads (residual: identity at start)
        self.image_projection = make_head(
            projection_dim, residual
        ).to(self.device_name)

        self.text_projection = make_head(
            projection_dim, residual
        ).to(self.device_name)

        self.eval()

    def encode_image(self, images):

        with torch.no_grad():
            features = self.clip.encode_image(
                images.to(self.device_name)
            )

        return apply_head(self.image_projection, features, self.residual)

    def encode_text(self, texts):

        tokens = self.tokenizer(texts).to(self.device_name)

        with torch.no_grad():
            features = self.clip.encode_text(tokens)

        return apply_head(self.text_projection, features, self.residual)

    def forward(self, images, texts):

        image_embeddings = self.encode_image(images)
        text_embeddings = self.encode_text(texts)

        return image_embeddings, text_embeddings

    def train(self, mode=True):
        super().train(mode)
        self.clip.eval()
        return self
