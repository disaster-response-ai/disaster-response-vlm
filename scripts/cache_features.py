"""
Encode every image and caption once with frozen CLIP and save the features.

The CLIP encoders are frozen and there is no data augmentation, so the
projection heads always see exactly these features. Caching them makes
training ~100x faster and gives identical results to training through
AdaptedCLIP, which re-encodes every image every epoch.

Run from the repository root (after prepare_data.py):
    python scripts/cache_features.py
"""

import argparse
import sys
from pathlib import Path

import open_clip
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]

MODEL_NAME = "ViT-B-32-quickgelu"
PRETRAINED = "openai"


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


class ImageDataset(Dataset):
    def __init__(self, paths, preprocess):
        self.paths = paths
        self.preprocess = preprocess

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(resolve(self.paths[index])) as image:
            return self.preprocess(image.convert("RGB"))


@torch.no_grad()
def encode_split(df, model, preprocess, tokenizer, device, batch_size,
                 num_workers):
    loader = DataLoader(
        ImageDataset(df["image_path"].tolist(), preprocess),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    image_features = []
    for i, images in enumerate(loader):
        image_features.append(model.encode_image(images.to(device)).cpu())
        if i % 20 == 0:
            print(f"  images {min((i + 1) * batch_size, len(df))}/{len(df)}")

    texts = df["text"].astype(str).tolist()
    text_features = []
    for start in range(0, len(texts), batch_size):
        tokens = tokenizer(texts[start:start + batch_size]).to(device)
        text_features.append(model.encode_text(tokens).cpu())

    # Raw (unnormalized) CLIP features: these are the inputs to the
    # projection heads, exactly as in AdaptedCLIP.
    return {
        "image_features": torch.cat(image_features).float(),
        "text_features": torch.cat(text_features).float(),
        "group_ids": df["group_id"].tolist(),
        "image_paths": df["image_path"].tolist(),
        "texts": texts,
        "model": f"{MODEL_NAME}/{PRETRAINED}",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits_dir", default="data/splits")
    parser.add_argument("--out_dir", default="data/features")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = args.device or pick_device()
    print(f"Device: {device}")

    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_NAME, pretrained=PRETRAINED
    )
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    model = model.to(device).eval()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for split in ["train", "val", "test"]:
        csv_path = Path(args.splits_dir) / f"{split}.csv"
        df = pd.read_csv(csv_path, dtype={"tweet_id": str, "image_id": str})
        print(f"Encoding {split}: {len(df)} pairs")

        features = encode_split(
            df, model, preprocess, tokenizer, device,
            args.batch_size, args.num_workers,
        )
        torch.save(features, out_dir / f"{split}.pt")
        print(f"  saved {out_dir / f'{split}.pt'}")


if __name__ == "__main__":
    sys.exit(main())
