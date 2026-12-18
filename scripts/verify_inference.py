
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.retrieval_engine import RetrievalEngine
from src.models.adapted_clip import apply_head
from src.evaluation.metrics import retrieval_metrics


@torch.inference_mode()
def main():

    engine = RetrievalEngine(batch_size=16)

    baseline_texts = []
    adapted_texts = []

    texts = engine.df["text"].astype(str).tolist()

    for start in range(0, len(texts), 32):

        batch = texts[start:start + 32]

        tokens = engine.clip.tokenizer(batch).to(
            engine.device
        )

        raw = engine.clip.model.encode_text(tokens).float()

        baseline_texts.append(
            F.normalize(raw, dim=-1)
        )

        adapted_texts.append(
            apply_head(
                engine.text_head,
                raw,
                engine.residual
            )
        )

        print(
            f"Encoded {min(start + 32, len(texts))}"
            f"/{len(texts)} queries"
        )

    baseline_metrics = retrieval_metrics(
        engine.baseline_index,
        torch.cat(baseline_texts, dim=0)
    )

    adapted_metrics = retrieval_metrics(
        engine.adapted_index,
        torch.cat(adapted_texts, dim=0)
    )

    saved = pd.read_csv(
        ROOT / "results/metrics/results.csv"
    )

    comparisons = [
        (
            "Frozen CLIP",
            baseline_metrics,
            saved[saved["ablation"] == "baseline"].iloc[0]
        ),
        (
            "Adapted CLIP",
            adapted_metrics,
            saved[
                (saved["ablation"] == "main") &
                (saved["seed"] == 42)
            ].iloc[0]
        )
    ]

    for name, actual, expected in comparisons:

        print(f"\n{name}")

        for metric, value in actual.items():

            reference = float(expected[metric])
            difference = abs(value - reference) * 100

            print(
                f"{metric}: "
                f"Actual={value*100:.2f}% | "
                f"Expected={reference*100:.2f}% | "
                f"Difference={difference:.3f} pp"
            )


if __name__ == "__main__":
    main()
