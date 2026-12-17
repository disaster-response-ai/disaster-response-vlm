"""
Train and evaluate everything on the cached CLIP features.

Runs:
  * Frozen CLIP baseline (no training)
  * Main adapted model: residual heads, temperature 0.07, 100% data
  * Non-residual heads (original random-init MLP heads) as an ablation
  * Temperature ablation: 0.03, 0.07, 0.10 (100% data)
  * Training-data-size ablation: 25%, 50%, 100% (temperature 0.07)

Every run uses the settings in configs/config.yaml (AdamW, lr, weight
decay, batch size, epochs, early-stopping patience), selects the best
epoch by validation Recall@5 and is evaluated once on the same test set.

Outputs:
  checkpoints/best_model.pt                 main adapted model (loads with
                                            src.inference.load_adapted_model)
  checkpoints/ablations/*.pt                one checkpoint per run
  results/metrics/results.csv / .json       all test metrics
  results/metrics/training_history.json     per-epoch loss and val metrics
  results/figures/*.png                     ablation plots
  results/qualitative/test_rankings.csv     per-query ranks, for error
                                            analysis and Gradio examples

Run from the repository root (after cache_features.py):
    python scripts/run_experiments.py
"""

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.metrics import retrieval_metrics  # noqa: E402
from src.models.adapted_clip import apply_head, make_head  # noqa: E402
from src.models.checkpoint import save_checkpoint  # noqa: E402
from src.models.loss import symmetric_info_nce  # noqa: E402


class ProjectionHeads(nn.Module):
    """Same heads as AdaptedCLIP, so checkpoints are interchangeable."""

    def __init__(self, projection_dim=512, residual=False):
        super().__init__()
        self.residual = residual
        self.image_projection = make_head(projection_dim, residual)
        self.text_projection = make_head(projection_dim, residual)

    def encode_image(self, features):
        return apply_head(self.image_projection, features, self.residual)

    def encode_text(self, features):
        return apply_head(self.text_projection, features, self.residual)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_features(features_dir, split):
    return torch.load(Path(features_dir) / f"{split}.pt", weights_only=True)


def subsample_groups(train, fraction, seed):
    """Keep a random fraction of training *groups* (not rows)."""
    if fraction >= 1.0:
        return train
    groups = sorted(set(train["group_ids"]))
    rng = random.Random(seed)
    keep = set(rng.sample(groups, max(1, round(len(groups) * fraction))))
    idx = [i for i, g in enumerate(train["group_ids"]) if g in keep]
    idx_t = torch.tensor(idx)
    return {
        "image_features": train["image_features"][idx_t],
        "text_features": train["text_features"][idx_t],
        "group_ids": [train["group_ids"][i] for i in idx],
    }


@torch.no_grad()
def evaluate(heads, data, top_k, device):
    image = data["image_features"].to(device)
    text = data["text_features"].to(device)
    if heads is None:  # frozen CLIP baseline
        return retrieval_metrics(image, text, top_k=top_k)
    heads.eval()
    return retrieval_metrics(
        heads.encode_image(image), heads.encode_text(text), top_k=top_k
    )


def train_heads(train, val, cfg, temperature, seed, device, ckpt_path,
                residual):
    set_seed(seed)
    tcfg = cfg["training"]
    top_k = tuple(cfg["evaluation"]["top_k"])

    heads = ProjectionHeads(
        cfg["model"]["projection_dim"], residual=residual
    ).to(device)
    optimizer = torch.optim.AdamW(
        heads.parameters(),
        lr=tcfg["learning_rate"],
        weight_decay=tcfg["weight_decay"],
    )

    image_all = train["image_features"].to(device)
    text_all = train["text_features"].to(device)
    n = image_all.shape[0]
    batch_size = tcfg["batch_size"]
    generator = torch.Generator().manual_seed(seed)

    best, bad_epochs, history = -1.0, 0, []

    if residual:
        # Epoch 0 = untrained residual head = exactly frozen CLIP.
        # Keeping it as a candidate means model selection on the
        # validation set can fall back to the baseline if training
        # never helps (reported as best_epoch 0).
        metrics = evaluate(heads, val, top_k, device)
        history.append({"epoch": 0, "train_loss": None, **metrics})
        best = metrics["recall@5"]
        save_checkpoint(heads, optimizer, 0, None, ckpt_path,
                        val_recall=best)

    for epoch in range(1, tcfg["epochs"] + 1):
        heads.train()
        order = torch.randperm(n, generator=generator)
        losses = []
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size].to(device)
            if len(idx) < 2:  # contrastive loss needs negatives
                continue
            loss = symmetric_info_nce(
                heads.encode_image(image_all[idx]),
                heads.encode_text(text_all[idx]),
                temperature=temperature,
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        train_loss = float(np.mean(losses))
        metrics = evaluate(heads, val, top_k, device)
        history.append({"epoch": epoch, "train_loss": train_loss, **metrics})
        print(
            f"    epoch {epoch:2d} | loss {train_loss:.4f} | "
            f"val R@1 {metrics['recall@1']:.4f} "
            f"R@5 {metrics['recall@5']:.4f} "
            f"R@10 {metrics['recall@10']:.4f}"
        )

        if metrics["recall@5"] > best:  # strict: ties keep the earlier
            best, bad_epochs = metrics["recall@5"], 0
            save_checkpoint(heads, optimizer, epoch, train_loss, ckpt_path,
                            val_recall=best)
        else:
            bad_epochs += 1
            if bad_epochs >= tcfg["patience"]:
                print("    early stopping")
                break

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    heads.image_projection.load_state_dict(checkpoint["image_projection"])
    heads.text_projection.load_state_dict(checkpoint["text_projection"])
    return heads, checkpoint["epoch"], history


@torch.no_grad()
def rank_of_correct(image_emb, text_emb):
    """1-based rank of the matching image for every text query."""
    sims = text_emb @ image_emb.T
    correct = sims.diag().unsqueeze(1)
    return (sims > correct).sum(dim=1) + 1, sims


def save_qualitative(test, heads, device, out_path, top_n=5):
    image = test["image_features"].to(device)
    text = test["text_features"].to(device)
    base_rank, base_sims = rank_of_correct(
        F.normalize(image, dim=-1), F.normalize(text, dim=-1)
    )
    heads.eval()
    adap_rank, adap_sims = rank_of_correct(
        heads.encode_image(image), heads.encode_text(text)
    )
    base_top = base_sims.topk(top_n, dim=1).indices.cpu()
    adap_top = adap_sims.topk(top_n, dim=1).indices.cpu()
    paths = test["image_paths"]

    rows = []
    for i, query in enumerate(test["texts"]):
        rows.append({
            "query": query,
            "correct_image": paths[i],
            "rank_baseline": int(base_rank[i]),
            "rank_adapted": int(adap_rank[i]),
            "rank_change": int(base_rank[i] - adap_rank[i]),
            "top5_baseline": " | ".join(paths[j] for j in base_top[i]),
            "top5_adapted": " | ".join(paths[j] for j in adap_top[i]),
        })
    df = pd.DataFrame(rows).sort_values("rank_change", ascending=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved per-query rankings to {out_path}")


def make_plots(results, baseline, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results)
    ks = ["recall@1", "recall@5", "recall@10"]

    for name, x_col, sub, xlabel in [
        ("temperature_ablation", "temperature",
         df[df.ablation.isin(["main", "temperature"])], "Temperature τ"),
        ("data_size_ablation", "train_fraction",
         df[df.ablation.isin(["main", "data_size"])],
         "Fraction of training groups"),
    ]:
        sub = sub.groupby(x_col)[ks].agg(["mean", "std"]).sort_index()
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        for k in ks:
            bars = ax.errorbar(sub.index, sub[(k, "mean")],
                               yerr=sub[(k, "std")].fillna(0),
                               marker="o", capsize=3, label=f"Adapted {k}")
            ax.axhline(baseline[k], linestyle="--", linewidth=1,
                       color=bars[0].get_color(), alpha=0.6)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Test recall")
        ax.set_title("Dashed: frozen CLIP baseline", fontsize=9)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(fig_dir / f"{name}.png", dpi=200)
        plt.close(fig)
    print(f"Saved plots to {fig_dir}/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--features_dir", default="data/features")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42],
                        help="e.g. --seeds 42 43 44 for mean ± std")
    parser.add_argument("--fractions", type=float, nargs="+",
                        default=[0.25, 0.5, 1.0])
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    device = args.device or (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    top_k = tuple(cfg["evaluation"]["top_k"])
    main_temp = cfg["training"]["temperature"]
    paths = cfg["paths"]

    train = load_features(args.features_dir, "train")
    val = load_features(args.features_dir, "val")
    test = load_features(args.features_dir, "test")
    print(
        f"Device {device} | train {len(train['group_ids'])} pairs, "
        f"val {len(val['group_ids'])}, test {len(test['group_ids'])}"
    )

    results, histories = [], {}

    baseline = evaluate(None, test, top_k, device)
    results.append({"run": "frozen_clip", "ablation": "baseline",
                    "head": "none",
                    "temperature": None, "train_fraction": 0.0,
                    "seed": None, "best_epoch": None, **baseline})
    print(f"Frozen CLIP test: {baseline}")

    # (ablation, temperature, train fraction, seed, residual head?)
    runs = []
    for seed in args.seeds:
        runs.append(("main", main_temp, 1.0, seed, True))
        # Original non-residual heads (random init) as an ablation
        runs.append(("non_residual", main_temp, 1.0, seed, False))
        for t in cfg["training"]["temperature_ablation"]:
            if not t == main_temp:
                runs.append(("temperature", t, 1.0, seed, True))
        for frac in args.fractions:
            if frac < 1.0:
                runs.append(("data_size", main_temp, frac, seed, True))

    ckpt_dir = Path(paths["checkpoint_dir"]) / "ablations"
    main_heads = None

    for ablation, temp, frac, seed, residual in runs:
        head = "res" if residual else "mlp"
        name = f"adapted_{head}_t{temp}_f{frac}_s{seed}"
        print(f"\n== {name} ({ablation})")
        train_sub = subsample_groups(train, frac, seed)
        ckpt = ckpt_dir / f"{name}.pt"
        heads, best_epoch, history = train_heads(
            train_sub, val, cfg, temp, seed, device, ckpt, residual
        )
        metrics = evaluate(heads, test, top_k, device)
        print(f"   test: {metrics}")
        results.append({"run": name, "ablation": ablation,
                        "head": "residual" if residual else "mlp",
                        "temperature": temp, "train_fraction": frac,
                        "train_pairs": len(train_sub["group_ids"]),
                        "seed": seed, "best_epoch": best_epoch, **metrics})
        histories[name] = history

        if ablation == "main" and main_heads is None:
            main_heads = heads
            shutil.copy(ckpt, Path(paths["checkpoint_dir"]) / "best_model.pt")

    metrics_dir = Path(paths["results_dir"]) / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(metrics_dir / "results.csv", index=False)
    with open(metrics_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    with open(metrics_dir / "training_history.json", "w") as f:
        json.dump(histories, f, indent=2)

    summary = (
        pd.DataFrame(results)
        .groupby(["ablation", "head", "temperature", "train_fraction"],
                 dropna=False)[list(baseline)]
        .agg(["mean", "std"]).round(4)
    )
    print("\n", summary.to_string())

    make_plots(results, baseline, Path(paths["results_dir"]) / "figures")
    save_qualitative(test, main_heads, device,
                     Path(paths["results_dir"]) / "qualitative"
                     / "test_rankings.csv")


if __name__ == "__main__":
    main()
