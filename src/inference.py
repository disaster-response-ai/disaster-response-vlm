
import torch
from PIL import Image

from src.models.clip_model import FrozenCLIP
from src.models.adapted_clip import AdaptedCLIP
from src.models.checkpoint import load_checkpoint


def get_model_device(model):
    """Get the device used by either CLIP implementation."""
    if hasattr(model, "device_name"):
        return model.device_name

    return model.device


def set_model_eval(model):
    """Set evaluation mode when supported."""
    if hasattr(model, "eval"):
        model.eval()


@torch.inference_mode()
def build_image_index(image_paths, model, batch_size=32):
    """
    Build a normalized image embedding index.

    Supports both FrozenCLIP and AdaptedCLIP.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    set_model_eval(model)

    device = get_model_device(model)

    all_embeddings = []
    valid_paths = []

    batch_images = []
    batch_paths = []

    for image_path in image_paths:
        try:
            with Image.open(image_path) as image:
                image_tensor = model.preprocess(
                    image.convert("RGB")
                )

            batch_images.append(image_tensor)
            batch_paths.append(str(image_path))

        except Exception as error:
            print(f"Skipping {image_path}: {error}")
            continue

        if len(batch_images) == batch_size:
            images = torch.stack(batch_images).to(device)
            embeddings = model.encode_image(images)

            all_embeddings.append(embeddings)
            valid_paths.extend(batch_paths)

            batch_images = []
            batch_paths = []

    # Process remaining images
    if batch_images:
        images = torch.stack(batch_images).to(device)
        embeddings = model.encode_image(images)

        all_embeddings.append(embeddings)
        valid_paths.extend(batch_paths)

    if not all_embeddings:
        raise ValueError("No valid images found.")

    image_embeddings = torch.cat(all_embeddings, dim=0)

    return image_embeddings, valid_paths


@torch.inference_mode()
def retrieve_images(
    query,
    image_embeddings,
    image_paths,
    model,
    top_k=5
):
    """
    Retrieve the top-k images matching a text query.

    Supports both FrozenCLIP and AdaptedCLIP.
    """

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    if len(image_paths) != image_embeddings.shape[0]:
        raise ValueError(
            "Image paths and embeddings have different lengths."
        )

    set_model_eval(model)

    device = get_model_device(model)

    text_embedding = model.encode_text([query])

    image_embeddings = image_embeddings.to(device)

    # Cosine similarity between normalized embeddings
    similarities = image_embeddings @ text_embedding.T
    similarities = similarities.squeeze(1)

    k = min(top_k, len(image_paths))

    scores, indices = torch.topk(similarities, k=k)

    results = []

    for score, index in zip(
        scores.cpu().tolist(),
        indices.cpu().tolist()
    ):
        results.append({
            "image_path": image_paths[index],
            "similarity": score
        })

    return results


def load_adapted_model(checkpoint_path, device=None):
    """
    Load adapted CLIP with trained projection heads.
    """

    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    residual = bool(saved.get("residual", False))

    model = AdaptedCLIP(device=device, residual=residual)

    model, checkpoint = load_checkpoint(
        model,
        checkpoint_path,
        device=model.device_name
    )

    model.eval()

    return model, checkpoint
