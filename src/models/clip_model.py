
import torch
import torch.nn.functional as F
import open_clip


class FrozenCLIP:
    def __init__(self, device=None):
        self.device = device or (
            "mps" if torch.backends.mps.is_available()
            else "cpu"
        )

        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32-quickgelu",
            pretrained="openai"
        )

        self.tokenizer = open_clip.get_tokenizer("ViT-B-32")

        self.model = self.model.to(self.device)
        self.model.eval()

        # Freeze all model parameters
        for param in self.model.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def encode_image(self, images):
        images = images.to(self.device)
        embeddings = self.model.encode_image(images)
        return F.normalize(embeddings, dim=-1)

    @torch.no_grad()
    def encode_text(self, texts):
        tokens = self.tokenizer(texts).to(self.device)
        embeddings = self.model.encode_text(tokens)
        return F.normalize(embeddings, dim=-1)

    @torch.no_grad()
    def similarity(self, image_embeddings, text_embeddings):
        return image_embeddings @ text_embeddings.T
