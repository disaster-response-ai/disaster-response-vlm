import hashlib
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from src.models.clip_model import FrozenCLIP
from src.models.adapted_clip import make_head, apply_head


ROOT = Path(__file__).resolve().parents[1]


class RetrievalEngine:

    def __init__(self, limit=None, batch_size=32):

        self.device = (
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )

        print(f"Using device: {self.device}")

        # Load the pretrained CLIP model once
        self.clip = FrozenCLIP(device=self.device)

        # Load the trained projection heads
        checkpoint = torch.load(
            ROOT / "checkpoints/best_model.pt",
            map_location="cpu",
            weights_only=True
        )

        self.residual = checkpoint.get("residual", False)

        self.image_head = make_head(
            residual=self.residual
        ).to(self.device)

        self.text_head = make_head(
            residual=self.residual
        ).to(self.device)

        self.image_head.load_state_dict(
            checkpoint["image_projection"]
        )

        self.text_head.load_state_dict(
            checkpoint["text_projection"]
        )

        self.image_head.eval()
        self.text_head.eval()

        # Load image metadata
        self.df = pd.read_csv(
            ROOT / "data/splits/test.csv"
        )

        if limit is not None:
            self.df = self.df.head(limit)

        self.df = self.df.reset_index(drop=True)

        # Build both indexes using shared image features
        self.build_indexes(batch_size)

    
    @torch.inference_mode()
    def build_indexes(self, batch_size):

        cache_dir = ROOT / "data/features"
        cache_dir.mkdir(parents=True, exist_ok=True)

        # Identify the exact image collection
        signature = [
            "ViT-B-32-quickgelu/openai"
        ]

        for path in self.df["image_path"]:
            file = ROOT / path
            stat = file.stat()
            signature.append(
                f"{path}:{stat.st_size}:{stat.st_mtime_ns}"
            )

        fingerprint = hashlib.sha256(
            "\n".join(signature).encode()
        ).hexdigest()[:16]

        cache_path = cache_dir / f"demo_{fingerprint}.pt"

        if cache_path.exists():

            print("Loading cached image features...")

            raw_features = torch.load(
                cache_path,
                map_location=self.device,
                weights_only=True
            )

        else:

            features = []

            for start in range(0, len(self.df), batch_size):

                batch = self.df.iloc[start:start + batch_size]
                images = []

                for path in batch["image_path"]:
                    with Image.open(ROOT / path) as image:
                        images.append(
                            self.clip.preprocess(
                                image.convert("RGB")
                            )
                        )

                images = torch.stack(images).to(self.device)

                raw = self.clip.model.encode_image(images).float()
                features.append(raw)

                print(
                    f"Indexed "
                    f"{min(start + batch_size, len(self.df))}"
                    f"/{len(self.df)} images"
                )

            raw_features = torch.cat(features, dim=0)

            torch.save(raw_features.cpu(), cache_path)

            print(f"Features saved to {cache_path}")

        self.baseline_index = F.normalize(
            raw_features, dim=-1
        )

        self.adapted_index = apply_head(
            self.image_head,
            raw_features,
            self.residual
        )


    @torch.inference_mode()
    def search(self, query, top_k=5):

        if not query.strip():
            raise ValueError("Please enter a query.")

        start = perf_counter()

        # Encode text once for both models
        tokens = self.clip.tokenizer([query]).to(self.device)

        raw_text = self.clip.model.encode_text(tokens).float()

        baseline_text = F.normalize(raw_text, dim=-1)

        adapted_text = apply_head(
            self.text_head,
            raw_text,
            self.residual
        )

        baseline = self.rank(
            self.baseline_index, baseline_text, top_k
        )

        adapted = self.rank(
            self.adapted_index, adapted_text, top_k
        )

        elapsed = (perf_counter() - start) * 1000

        return {
            "baseline": baseline,
            "adapted": adapted,
            "latency_ms": elapsed
        }

    def rank(self, index, query_embedding, top_k):

        similarities = (index @ query_embedding.T).squeeze(1)

        scores, indices = torch.topk(
            similarities,
            k=min(top_k, len(self.df))
        )

        results = []

        for rank, (score, idx) in enumerate(
            zip(scores.cpu().tolist(), indices.cpu().tolist()),
            start=1
        ):
            row = self.df.iloc[idx]

            results.append({
                "rank": rank,
                "image_path": str(ROOT / row["image_path"]),
                "similarity": score,
                "text": row["text"],
                "event": row["event"]
            })

        return results
