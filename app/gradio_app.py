import sys
from pathlib import Path

import gradio as gr
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.retrieval_engine import RetrievalEngine


# ============================================================
# INITIALIZE RETRIEVAL ENGINE
# ============================================================

engine = RetrievalEngine(batch_size=16)


# ============================================================
# RETRIEVAL FUNCTIONS
# ============================================================

def format_results(results):

    gallery = []
    details = []

    for item in results:

        caption = (
            f"#{item['rank']} | "
            f"Cosine: {item['similarity']:.3f} | "
            f"{item['event'].replace('_', ' ').title()}"
        )

        with Image.open(item["image_path"]) as image:
            gallery.append(
                (image.convert("RGB"), caption)
            )

        details.append([
            item["rank"],
            round(item["similarity"], 4),
            item["event"],
            item["text"]
        ])

    return gallery, details


def search(query, top_k):

    if not query or not query.strip():
        raise gr.Error("Please enter a search query.")

    results = engine.search(query.strip(), int(top_k))

    baseline_gallery, baseline_details = format_results(
        results["baseline"]
    )

    adapted_gallery, adapted_details = format_results(
        results["adapted"]
    )

    status = (
        f"**Search latency:** {results['latency_ms']:.2f} ms"
        f" | **Indexed images:** {len(engine.df):,}"
        f" | **Device:** {engine.device.upper()}"
    )

    return (
        baseline_gallery,
        adapted_gallery,
        baseline_details,
        adapted_details,
        status
    )


# ============================================================
# EXPERIMENTAL RESULTS
# ============================================================

metrics = pd.read_csv(
    ROOT / "results/metrics/results.csv"
)

metric_columns = [
    "recall@1",
    "recall@5",
    "recall@10"
]

summary = (
    metrics.groupby(
        ["ablation", "temperature", "train_fraction"],
        dropna=False
    )[metric_columns]
    .mean()
    .mul(100)
    .round(2)
    .reset_index()
)

summary = summary.astype(object).where(
    pd.notna(summary), ""
)

summary = summary.rename(columns={
    "ablation": "Experiment",
    "temperature": "Temperature",
    "train_fraction": "Training fraction",
    "recall@1": "Recall@1 (%)",
    "recall@5": "Recall@5 (%)",
    "recall@10": "Recall@10 (%)"
})


# Calculate headline metrics directly from saved results

baseline_r5 = metrics.loc[
    metrics["ablation"] == "baseline",
    "recall@5"
].mean() * 100

adapted_r5 = metrics.loc[
    metrics["ablation"] == "main",
    "recall@5"
].mean() * 100

improvement = adapted_r5 - baseline_r5

trainable_parameters = sum(
    p.numel()
    for head in [engine.image_head, engine.text_head]
    for p in head.parameters()
    if p.requires_grad
)

num_events = engine.df["event"].nunique()


# ============================================================
# MODEL COMPARISON PLOT
# ============================================================

def create_comparison_plot():

    configurations = [
        (
            "Frozen CLIP",
            metrics["ablation"] == "baseline",
            "#94a3b8"
        ),
        (
            "Non-residual MLP",
            metrics["ablation"] == "non_residual",
            "#c97a73"
        ),
        (
            "Residual (0.07)",
            metrics["ablation"] == "main",
            "#3978bc"
        ),
        (
            "Residual (0.03)",
            (metrics["ablation"] == "temperature") &
            np.isclose(metrics["temperature"], 0.03),
            "#0d9488"
        )
    ]

    x = np.arange(3)
    width = 0.19

    fig, ax = plt.subplots(figsize=(11, 5))

    for i, (name, mask, color) in enumerate(configurations):

        subset = metrics.loc[mask, metric_columns]

        if subset.empty:
            continue

        means = subset.mean().values * 100
        stds = subset.std().fillna(0).values * 100

        bars = ax.bar(
            x + (i - 1.5) * width,
            means,
            width,
            yerr=stds,
            capsize=3,
            label=name,
            color=color
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            padding=4,
            fontsize=8
        )

    ax.set_xticks(x)

    ax.set_xticklabels([
        "Recall@1",
        "Recall@5",
        "Recall@10"
    ])

    ax.set_ylabel("Test recall (%)")
    ax.set_ylim(0, 60)

    ax.set_title(
        "Disaster image retrieval performance",
        fontsize=14,
        fontweight="bold"
    )

    ax.legend(loc="upper left", fontsize=9)

    ax.grid(axis="y", alpha=0.15)
    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    output = ROOT / "results/figures/model_comparison.png"
    output.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        output,
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        output.with_suffix(".pdf"),
        bbox_inches="tight"
    )

    plt.close(fig)

    return fig


# ============================================================
# QUALITATIVE ANALYSIS
# ============================================================

rankings = pd.read_csv(
    ROOT / "results/qualitative/test_rankings.csv"
)

improved_count = int((
    (rankings["rank_baseline"] > 5) &
    (rankings["rank_adapted"] <= 5)
).sum())

worsened_count = int((
    (rankings["rank_baseline"] <= 5) &
    (rankings["rank_adapted"] > 5)
).sum())

both_success_count = int((
    (rankings["rank_baseline"] <= 5) &
    (rankings["rank_adapted"] <= 5)
).sum())

both_failed_count = int((
    (rankings["rank_baseline"] > 5) &
    (rankings["rank_adapted"] > 5)
).sum())


def create_qualitative_plot():

    labels = [
        "Improved",
        "Worsened",
        "Both succeed",
        "Both miss"
    ]

    values = [
        improved_count,
        worsened_count,
        both_success_count,
        both_failed_count
    ]

    colors = [
        "#0d9488",
        "#c97a73",
        "#3978bc",
        "#cbd5e1"
    ]

    fig, ax = plt.subplots(figsize=(8, 3.5))

    bars = ax.barh(
        labels,
        values,
        color=colors
    )

    ax.bar_label(
        bars,
        padding=6,
        fontsize=10
    )

    ax.set_xlim(0, max(values) * 1.15)
    ax.set_xlabel("Number of test queries")

    ax.set_title(
        "Top-5 retrieval outcomes after adaptation",
        fontweight="bold"
    )

    ax.invert_yaxis()

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    output = ROOT / "results/figures/qualitative_outcomes.png"
    output.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        output,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    return fig


# ============================================================
# APPLICATION INTERFACE
# ============================================================

with gr.Blocks(title="CrisisLens") as demo:

    # --------------------------------------------------------
    # HEADER
    # --------------------------------------------------------

    gr.Markdown(f"""
    # CrisisLens

    **Vision-language image retrieval for humanitarian response**

    Compare pretrained CLIP with disaster-adapted CLIP using natural-language queries.

    | Indexed test images | Disaster events | Mean Recall@5 improvement (τ = 0.07) | Adaptation parameters |
    |---:|---:|---:|---:|
    | {len(engine.df):,} | {num_events} | {improvement:+.2f} pp | {trainable_parameters / 1e6:.2f}M |
    """)


    # ========================================================
    # TAB 1 — IMAGE SEARCH
    # ========================================================

    with gr.Tab("Image Search"):

        query = gr.Textbox(
            label="Search query",
            placeholder="Describe the disaster images you need...",
            value="Flooded streets with submerged vehicles"
        )

        with gr.Row():

            top_k = gr.Slider(
                minimum=1,
                maximum=10,
                value=5,
                step=1,
                label="Number of results"
            )

            search_button = gr.Button(
                "Search both models",
                variant="primary"
            )

        gr.Examples(
            examples=[
                ["Flooded streets with submerged vehicles"],
                ["Collapsed buildings after an earthquake"],
                ["Wildfires destroying residential areas"],
                ["Emergency relief supplies"],
                ["Roads damaged by a hurricane"],
                ["People receiving humanitarian assistance"],
                ["Military aircraft evacuating disaster victims"]
            ],
            inputs=query
        )

        status = gr.Markdown()

        with gr.Row():

            # Frozen baseline

            with gr.Column():

                gr.Markdown("## Frozen CLIP")

                gr.Markdown(
                    "Pretrained zero-shot baseline"
                )

                baseline_gallery = gr.Gallery(
                    label="Baseline retrieval results",
                    columns=2,
                    height=500
                )

                baseline_details = gr.Dataframe(
                    headers=[
                        "Rank",
                        "Cosine similarity",
                        "Disaster",
                        "Original text"
                    ],
                    interactive=False
                )

            # Adapted model

            with gr.Column():

                gr.Markdown("## Adapted CLIP")

                gr.Markdown(
                    "Disaster-domain residual adaptation"
                )

                adapted_gallery = gr.Gallery(
                    label="Adapted retrieval results",
                    columns=2,
                    height=500
                )

                adapted_details = gr.Dataframe(
                    headers=[
                        "Rank",
                        "Cosine similarity",
                        "Disaster",
                        "Original text"
                    ],
                    interactive=False
                )

        outputs = [
            baseline_gallery,
            adapted_gallery,
            baseline_details,
            adapted_details,
            status
        ]

        search_button.click(
            fn=search,
            inputs=[query, top_k],
            outputs=outputs
        )

        query.submit(
            fn=search,
            inputs=[query, top_k],
            outputs=outputs
        )

        gr.Markdown("""
        **Note:** Cosine similarity is a ranking score,
        not a calibrated probability of relevance.
        Absolute similarity scores from the two
        embedding spaces are not directly comparable.
        """)


    # ========================================================
    # TAB 2 — EXPERIMENTAL RESULTS
    # ========================================================

    with gr.Tab("Experimental Results"):

        gr.Markdown("""
        ## Held-out test performance

        Recall@K (%) on 1,058 held-out image-text pairs.

        Adapted results are averaged across seeds
        42, 43 and 44. Error bars represent sample
        standard deviations across these runs.
        The frozen baseline is a single evaluation.
        """)

        gr.Plot(
            value=create_comparison_plot(),
            label="Model Performance Comparison"
        )

        gr.Dataframe(
            value=summary,
            interactive=False
        )

        gr.Markdown("## Ablation studies")

        with gr.Row():

            gr.Image(
                value=str(
                    ROOT /
                    "results/figures/temperature_ablation.png"
                ),
                label="Temperature ablation",
                interactive=False
            )

            gr.Image(
                value=str(
                    ROOT /
                    "results/figures/data_size_ablation.png"
                ),
                label="Training-data-size ablation",
                interactive=False
            )

        gr.Markdown(f"""
        ## Key findings

        - Residual adaptation improves mean test
          Recall@5 from **{baseline_r5:.2f}%**
          to **{adapted_r5:.2f}%** at temperature 0.07.

        - Non-residual projection heads perform worse
          than frozen CLIP.

        - Temperature 0.03 produces the highest observed
          mean test recall among tested configurations.

        - The residual architecture preserves the
          pretrained representation and learns
          a domain-specific correction.

        - The live application uses the main residual
          checkpoint (temperature 0.07, seed 42).
        """)


    # ========================================================
    # TAB 3 — QUALITATIVE ANALYSIS
    # ========================================================

    with gr.Tab("Qualitative Analysis"):

        gr.Markdown("""
        ## Understanding adaptation successes and failures

        Analysis of ground-truth retrieval ranks for
        frozen CLIP and the main adapted checkpoint
        (temperature 0.07, seed 42).
        """)

        gr.Markdown(f"""
        | Ground truth enters top 5 | Ground truth leaves top 5 | Both models succeed | Both models miss |
        |---:|---:|---:|---:|
        | {improved_count} | {worsened_count} | {both_success_count} | {both_failed_count} |
        """)

        gr.Plot(
            value=create_qualitative_plot(),
            label="Retrieval outcomes"
        )

        gr.Markdown("## Selected retrieval examples")

        qualitative_path = (
            ROOT /
            "results/figures/qualitative_examples.png"
        )

        if qualitative_path.exists():

            gr.Image(
                value=str(qualitative_path),
                label="Ground truth and top-1 predictions",
                interactive=False
            )

        else:

            gr.Markdown(
                "Generate the qualitative figure using "
                "`python scripts/qualitative_analysis.py`."
            )

        gr.Markdown("""
        ## Interpretation

        Selected examples suggest that domain adaptation
        can improve retrieval related to humanitarian
        assistance and disaster consequences, including
        evacuations and water access.

        However, it may also reduce retrieval accuracy
        for specific visual representations such as
        meteorological maps and forecasting graphics.

        These selected examples illustrate potential
        failure modes and are not a representative
        random sample.

        Moreover, evaluating retrieval using only one
        paired ground-truth image may underestimate
        semantic relevance when multiple images match
        the same query.
        """)


    # ========================================================
    # TAB 4 — ABOUT
    # ========================================================

    with gr.Tab("About"):

        gr.Markdown("""
        # About CrisisLens

        CrisisLens is a research prototype for
        disaster-related image retrieval using
        vision-language Transformers.

        ## Research objective

        Can lightweight contrastive adaptation
        improve disaster-image retrieval compared
        with frozen pretrained CLIP?

        ## Model architecture

        ### Frozen CLIP baseline

        - Pretrained CLIP ViT-B/32 image encoder.
        - Pretrained CLIP Text Transformer.
        - 512-dimensional image and text embeddings.
        - L2 normalization and cosine similarity.
        - No additional training.

        ### Adapted CLIP

        - Frozen pretrained CLIP encoders.
        - Independent residual projection heads.
        - Linear → GELU → Linear architecture.
        - Zero-initialized final projection layers.
        - Symmetric InfoNCE contrastive loss.
        - AdamW optimization.
        - Checkpoint selection using validation Recall@5.

        ## Dataset

        CrisisMMD is a multimodal dataset containing
        social-media images and text from seven natural
        disaster events.

        | Split | Image-text pairs |
        |---|---:|
        | Training | 5,860 |
        | Validation | 1,058 |
        | Test | 1,058 |

        The dataset splits account for duplicate groups,
        and validation and test sets retain one pair
        per group.

        **Dataset source:**
        [QCRI/CrisisMMD](https://huggingface.co/datasets/QCRI/CrisisMMD)

        ## Efficient inference

        Rather than loading two independent CLIP models,
        CrisisLens shares one pretrained image and text encoder.

        Raw image features are computed once and cached
        persistently. The baseline uses normalized CLIP
        embeddings, while the adapted model applies
        its learned residual projection heads.

        At query time, the text is encoded once and
        compared with both cached image indexes.

        ## Intended use

        CrisisLens explores how natural-language image
        retrieval could support humanitarian analysts,
        disaster response researchers and organizations
        managing large collections of disaster-related
        images.

        ## Limitations

        - Social-media captions may be noisy or ambiguous.
        - The paired image is not necessarily the only
          relevant retrieval result.
        - The dataset covers a limited collection of
          historical disaster events.
        - Domain adaptation may weaken some
          general-purpose retrieval capabilities.
        - Retrieved images and associated information
          require human verification.

        CrisisLens is a research prototype, not an
        autonomous emergency response system.

        ---

        **Deep Learning Group Project — CentraleSupélec**

        Vision-Language Transformers for Disaster
        Response Image Retrieval.
        """)


# ============================================================
# LAUNCH APPLICATION
# ============================================================

if __name__ == "__main__":
    demo.launch(share=False)
