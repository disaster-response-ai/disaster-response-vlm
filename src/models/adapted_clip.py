
import torch
import torch.nn as nn
import torch.nn.functional as F
import open_clip


class AdaptedCLIP(nn.Module):

    def __init__(self, device=None, projection_dim=512):

        super().__init__()

        self.device_name = device or (
            "mps" if torch.backends.mps.is_available()
            else "cpu"
        )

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

        # Trainable image projection head
        self.image_projection = nn.Sequential(
            nn.Linear(512, 512),
            nn.GELU(),
            nn.Linear(512, projection_dim)
        )

        # Trainable text projection head
        self.text_projection = nn.Sequential(
            nn.Linear(512, 512),
            nn.GELU(),
            nn.Linear(512, projection_dim)
        )

        self.image_projection = self.image_projection.to(
            self.device_name
        )

        self.text_projection = self.text_projection.to(
            self.device_name
        )

        self.eval()

    def encode_image(self, images):

        with torch.no_grad():
            features = self.clip.encode_image(
                images.to(self.device_name)
            )

        projected = self.image_projection(features)

        return F.normalize(projected, dim=-1)

    def encode_text(self, texts):

        tokens = self.tokenizer(texts).to(self.device_name)

        with torch.no_grad():
            features = self.clip.encode_text(tokens)

        projected = self.text_projection(features)

        return F.normalize(projected, dim=-1)

    def forward(self, images, texts):

        image_embeddings = self.encode_image(images)
        text_embeddings = self.encode_text(texts)

        return image_embeddings, text_embeddings

    def train(self, mode=True):
        super().train(mode)
        self.clip.eval()
        return self

  