
from pathlib import Path

from src.models.clip_model import FrozenCLIP
from src.inference import build_image_index, retrieve_images


def main():
    model = FrozenCLIP()

    image_dir = Path("data/test_images")
    image_paths = list(image_dir.glob("*"))

    if not image_paths:
        raise ValueError("No test images found in data/test_images")

    print(f"Indexing {len(image_paths)} images...")

    image_embeddings, valid_paths = build_image_index(
        image_paths,
        model
    )

    queries = [
        "flooded streets with submerged vehicles",
        "collapsed buildings after an earthquake",
        "wildfire destroying a forest"
    ]

    for query in queries:
        print(f"\nQuery: {query}")

        results = retrieve_images(
            query,
            image_embeddings,
            valid_paths,
            model,
            top_k=3
        )

        for rank, result in enumerate(results, start=1):
            print(
                f"{rank}. {result['image_path']} "
                f"(similarity: {result['similarity']:.4f})"
            )


if __name__ == "__main__":
    main()
