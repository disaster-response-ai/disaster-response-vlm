import torch
import torch.nn.functional as F


@torch.no_grad()
def retrieval_metrics(image_embeddings, text_embeddings, top_k=(1, 5, 10)):
    image_embeddings = F.normalize(image_embeddings, dim=-1)
    text_embeddings = F.normalize(text_embeddings, dim=-1)

    similarities = text_embeddings @ image_embeddings.T

    targets = torch.arange(
        similarities.shape[0],
        device=similarities.device
    )

    results = {}

    for k in top_k:
        actual_k = min(k, similarities.shape[1])
        predictions = similarities.topk(actual_k, dim=1).indices

        correct = (predictions == targets.unsqueeze(1)).any(dim=1)
        results[f"recall@{k}"] = correct.float().mean().item()

    return results