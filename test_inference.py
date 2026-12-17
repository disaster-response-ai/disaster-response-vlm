
from pathlib import Path

from src.models.clip_model import FrozenCLIP
from src.models.adapted_clip import AdaptedCLIP
from src.inference import build_image_index, retrieve_images

image_paths = [
    Path("data/test_images/flood.jpg"),
    Path("data/test_images/earthquake.jpg"),
    Path("data/test_images/wildfire.jpg")
]

query = "flooded streets with submerged vehicles"

# Test baseline
baseline = FrozenCLIP()

baseline_embeddings, baseline_paths = build_image_index(
    image_paths, baseline
)

baseline_results = retrieve_images(
    query, baseline_embeddings, baseline_paths, baseline
)

print("\nBASELINE RESULTS")
for result in baseline_results:
    print(result)

# Test adapted architecture (random projection heads)
adapted = AdaptedCLIP()

adapted_embeddings, adapted_paths = build_image_index(
    image_paths, adapted
)

adapted_results = retrieve_images(
    query, adapted_embeddings, adapted_paths, adapted
)

print("\nADAPTED RESULTS")
for result in adapted_results:
    print(result)

print("\nInference tests passed!")
