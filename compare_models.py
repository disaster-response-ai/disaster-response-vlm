from src.models.clip_model import FrozenCLIP
from src.inference import (
    build_image_index,
    retrieve_images,
    load_adapted_model
)

image_paths = [
    "data/test_images/flood.jpg",
    "data/test_images/earthquake.jpg",
    "data/test_images/wildfire.jpg"
]

# Baseline
baseline = FrozenCLIP()

baseline_embeddings, baseline_paths = build_image_index(
    image_paths, baseline
)

# Adapted
adapted, checkpoint = load_adapted_model(
    "checkpoints/best_model.pt"
)

adapted_embeddings, adapted_paths = build_image_index(
    image_paths, adapted
)

query = "flooded streets with submerged vehicles"

baseline_results = retrieve_images(
    query, baseline_embeddings, baseline_paths, baseline
)

adapted_results = retrieve_images(
    query, adapted_embeddings, adapted_paths, adapted
)

print("BASELINE:", baseline_results)
print("ADAPTED:", adapted_results)