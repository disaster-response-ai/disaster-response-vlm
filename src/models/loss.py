
import torch
import torch.nn.functional as F


def symmetric_info_nce(image_embeddings, text_embeddings, temperature=0.07):
    """
    Symmetric contrastive loss.

    image_embeddings: [batch_size, embedding_dim]
    text_embeddings:  [batch_size, embedding_dim]
    """

    image_embeddings = F.normalize(image_embeddings, dim=-1)
    text_embeddings = F.normalize(text_embeddings, dim=-1)

    # Similarity between every image and every text
    logits = image_embeddings @ text_embeddings.T
    logits = logits / temperature

    # Diagonal entries are the matching image-text pairs
    labels = torch.arange(
        logits.shape[0],
        device=logits.device
    )

    image_to_text_loss = F.cross_entropy(logits, labels)
    text_to_image_loss = F.cross_entropy(logits.T, labels)

    loss = (image_to_text_loss + text_to_image_loss) / 2

    return loss
