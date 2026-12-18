# CrisisLens: Disaster Image Retrieval with Vision-Language Transformers


CrisisLens is a text-to-image retrieval system for disaster-related social media. It compares frozen pretrained CLIP with a lightweight, disaster-adapted CLIP model, allowing users to search a collection of images with natural-language queries and inspect the results side by side.

The project investigates how contrastive domain adaptation can improve retrieval without fine-tuning the full pretrained model.

## Highlights

- **1,058** held-out test images across **7** disaster events.
- **1.05 million** trainable parameters; both pretrained Transformer encoders remain frozen.
- **+7.06 percentage points** in mean test Recall@5 with the main residual adaptation configuration (temperature 0.07).
- **40.58% Recall@5** for the highest-performing observed temperature configuration (0.03), versus 29.21% for frozen CLIP.
- Interactive Gradio demo, cached image features, controlled ablations and qualitative error analysis.

## Interactive Demo

CrisisLens enables natural-language disaster image retrieval
and side-by-side comparison of frozen and domain-adapted CLIP.

![CrisisLens interactive retrieval demo](results/figures/crisislens_demo.png)

*Example of disaster image retrieval using a natural-language
query, comparing frozen CLIP with disaster-adapted CLIP.*

## 1. Motivation and research question

Social media posts produced during disasters can contain information about damaged infrastructure, affected communities and relief operations. Searching large image collections manually is difficult, and keyword matching alone may miss relevant visual information.

**Research question:** Can lightweight contrastive adaptation of pretrained vision-language Transformers improve disaster-image retrieval compared with frozen pretrained CLIP?

CrisisLens explores how natural-language search could help humanitarian analysts and disaster-response researchers locate relevant visual material. This is a research prototype, not an operational emergency decision system.

## 2. Dataset

We use [CrisisMMD](https://huggingface.co/datasets/QCRI/CrisisMMD), a multimodal dataset of images and social-media posts from seven natural disasters:

- California wildfires
- Hurricane Harvey
- Hurricane Irma
- Hurricane Maria
- Mexico earthquake
- Iran–Iraq earthquake
- Sri Lanka floods

The preparation pipeline selects informative image-text pairs, filters invalid samples, detects exact and near-duplicate images using SHA-256 and perceptual hashing, and merges groups sharing a tweet ID or normalized tweet text.

Groups are separated into approximately 70% training, 15% validation and 15% test (seed 42). Validation and test retain one image-text pair per group to simplify paired retrieval evaluation.

| Split | Image-text pairs | Groups |
|---|---:|---:|
| Training | 5,860 | 4,935 |
| Validation | 1,058 | 1,058 |
| Test | 1,058 | 1,058 |
| **Total** | **7,976** | **7,051** |

The initial selected collection contains 8,445 pairs before reducing validation and test to one pair per group. Group separation reduces leakage from detected duplicates and repeated captions; it does not guarantee that all semantically related content remains separated.

Dataset manifests and statistics: [data/splits/](data/splits/).

## 3. Model architecture

### Frozen CLIP baseline

We use OpenCLIP's `ViT-B-32-quickgelu` architecture with `openai` pretrained weights. Its Vision Transformer and text Transformer independently map images and text into a shared 512-dimensional embedding space.

After L2 normalization, image and text embeddings are compared by cosine similarity:

$$
s(I,T)=\frac{z_I^\top z_T}{\lVert z_I\rVert_2\lVert z_T\rVert_2}.
$$

The baseline retrieves the top-ranked images without any additional training.

### Residual domain adaptation

Rather than fine-tuning the Transformer encoders, we train two independent projection heads (one for images, one for text). Each head contains `Linear(512, 512) → GELU → Linear(512, 512)`.

For a raw CLIP feature vector $x$, the adapted embedding is

$$
z=\mathrm{normalize}\left(x+W_2\mathrm{GELU}(W_1x+b_1)+b_2\right).
$$

The final linear layer is zero-initialized, so the initial residual model reproduces the normalized pretrained representation. Training learns a domain-specific correction instead of replacing that representation from the start.

There are 1,050,624 trainable parameters across the two heads. The pretrained CLIP encoders remain frozen.

```mermaid
flowchart LR
    I[Disaster image] --> IE[Frozen CLIP image Transformer]
    T[Text query] --> TE[Frozen CLIP text Transformer]
    IE --> IF[Raw image features]
    TE --> TF[Raw text features]
    IF --> IB[L2 normalization]
    TF --> TB[L2 normalization]
    IB --> B[Frozen cosine similarity]
    TB --> B
    IF --> IA[Residual image head + normalization]
    TF --> TA[Residual text head + normalization]
    IA --> A[Adapted cosine similarity]
    TA --> A
    B --> R[Side-by-side top-K results]
    A --> R
```

A non-residual MLP configuration is also evaluated as an architectural ablation.


#### Residual vs. Non-residual Projection Heads

```mermaid
flowchart TD
    subgraph A["Non-residual projection"]
        A1["Frozen CLIP embedding"] --> A2["Trainable MLP"]
        A2 --> A3["L2 normalization"]
        A3 --> A4["Adapted embedding"]
    end

    subgraph B["Residual projection"]
        B1["Frozen CLIP embedding"] --> B2["Trainable MLP"]
        B2 --> B3(("+"))
        B1 -->|Skip connection| B3
        B3 --> B4["L2 normalization"]
        B4 --> B5["Adapted embedding"]
    end

    style A2 fill:#fff3cd,stroke:#d97706,color:#333
    style B2 fill:#fff3cd,stroke:#d97706,color:#333
    style B3 fill:#dcfce7,stroke:#16a34a,color:#333
    style B5 fill:#dcfce7,stroke:#16a34a,color:#333
```

The residual connection retains a direct path from the pretrained representation
while learning a domain-specific correction.

### Contrastive learning objective

For a batch of $N$ paired examples, normalized image and text embeddings define the similarity matrix

$$
S_{ij}=\frac{(z_i^I)^\top z_j^T}{\tau}.
$$

Matching image-text pairs form the diagonal; other batch positions are treated as negatives. The symmetric InfoNCE objective averages image-to-text and text-to-image cross-entropy:

$$
\mathcal{L}=\frac{\mathrm{CE}(S,y)+\mathrm{CE}(S^\top,y)}{2},
\qquad y=(0,\ldots,N-1).
$$

This encourages matching pairs to have higher similarity than in-batch negatives.

## 4. Training and experimental protocol

Since the CLIP encoders are frozen and the pipeline does not use stochastic image augmentation, raw CLIP features can be computed once and reused for all projection-head experiments.

| Parameter | Value |
|---|---|
| Backbone | OpenCLIP ViT-B/32 (OpenAI weights) |
| Embedding / projection dimension | 512 |
| Trainable components | Two projection heads |
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Weight decay | 0.01 |
| Batch size | 32 |
| Maximum epochs | 10 |
| Early stopping patience | 3 |
| Main temperature | 0.07 |
| Temperature ablation | 0.03, 0.07, 0.10 |
| Training-group fractions | 25%, 50%, 100% |
| Random seeds | 42, 43, 44 |
| Checkpoint selection | Validation Recall@5 |

Adapted configurations are trained independently for each seed. The best epoch is selected on validation Recall@5, then evaluated on the common held-out test set. Subsampling for the data-size ablation uses whole training groups, not individual rows.

Configuration: [configs/config.yaml](configs/config.yaml). Experiment runner: [scripts/run_experiments.py](scripts/run_experiments.py).

## 5. Experimental results

### Text-to-image retrieval

Recall@K measures the percentage of queries for which the paired ground-truth image appears among the top K retrieved images. All configurations use the same test collection of 1,058 image-text pairs.

Values are percentages (mean ± sample standard deviation over three seeds for adapted models). The frozen baseline is evaluated once.

| Model | Temperature | Training-group fraction | Recall@1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|---:|
| Frozen CLIP | — | — | 15.03 | 29.21 | 38.00 |
| Non-residual MLP | 0.07 | 100% | 8.92 ± 0.43 | 25.43 ± 0.53 | 36.55 ± 0.24 |
| Residual — main | 0.07 | 100% | 17.71 ± 0.63 | 36.26 ± 0.89 | 46.44 ± 0.96 |
| Residual | 0.03 | 100% | **22.27 ± 0.30** | **40.58 ± 0.71** | **49.62 ± 0.28** |
| Residual | 0.10 | 100% | 15.28 ± 0.58 | 32.23 ± 0.25 | 42.85 ± 0.76 |
| Residual | 0.07 | 25% | 18.18 ± 0.97 | 34.66 ± 0.38 | 43.48 ± 0.65 |
| Residual | 0.07 | 50% | 17.71 ± 0.30 | 34.88 ± 0.16 | 45.27 ± 0.19 |

The main residual model improves mean Recall@5 by **7.06 percentage points** (computed from unrounded results). The non-residual MLP performs worse than frozen CLIP on all three metrics, supporting the importance of residual connections in this setting.

The temperature of 0.03 produces the highest observed mean test recall among the configurations evaluated. This is an exploratory ablation result on the shared test set, not an independently validated estimate after selecting the best temperature. The interactive demo uses the main configuration (temperature 0.07, seed 42).

### Ablation studies

| Temperature | Training-data size |
|---|---|
| ![Temperature ablation](results/figures/temperature_ablation.png) | ![Training data size ablation](results/figures/data_size_ablation.png) |

Lowering the temperature to 0.03 improves all three recall metrics in these experiments. Increasing the training-group fraction from 25% to 100% improves Recall@5 and Recall@10, but does not produce a monotonic improvement in Recall@1.

Complete results: [results.csv](results/metrics/results.csv) · [training history](results/metrics/training_history.json).

## 6. Qualitative analysis

Comparing the ground-truth image ranks of frozen CLIP and the main adapted checkpoint (seed 42) gives:

| Top-5 outcome | Test queries |
|---|---:|
| Ground truth enters top 5 after adaptation | 146 |
| Ground truth leaves top 5 after adaptation | 68 |
| Both models retrieve the ground truth in top 5 | 241 |
| Both models miss the ground truth in top 5 | 603 |
| **Total** | **1,058** |

Example improvements include an evacuation-related post whose paired image moves from rank 269 to rank 1, and a water-access-related post whose paired image moves from rank 215 to rank 4.

Failure examples include storm imagery and forecasting graphics whose ranks worsen from 4 to 162 and from 3 to 97.

![Qualitative retrieval examples](results/figures/qualitative_examples.png)

These selected examples illustrate potential strengths and failure modes; they are not a representative random sample. An image other than the paired ground truth may still be semantically relevant.

Per-query results: [test_rankings.csv](results/qualitative/test_rankings.csv).

### Key findings and discussion

#### Where adaptation helps

- **Humanitarian response:** In selected examples involving evacuation and water access, the adapted model substantially improves the rank of the paired image. This suggests that adaptation can strengthen alignment between crisis-specific terminology and visual content.
- **Residual architecture:** The residual model outperforms the non-residual MLP across all three recall metrics at temperature 0.07 with the full training split. Starting from the pretrained representation and learning a correction is more effective in this experimental setting.
- **Overall improvement:** For the main checkpoint (seed 42), 146 queries enter the top 5 after adaptation, while 68 leave it: a net gain of 78 successful queries out of 1,058. Across three seeds, the main configuration improves mean Recall@5 by 7.06 percentage points.

#### Where adaptation struggles

- **Satellite imagery and forecasting graphics:** The frozen model performs better in the selected failure examples, suggesting a possible trade-off between disaster-specific specialization and general-purpose visual retrieval.
- **Persistent retrieval failures:** Both models miss the paired image in the top 5 for 603 queries. Noisy or ambiguous social-media captions, limited domain coverage and the use of a single paired image as ground truth may contribute to this result.

#### Potential explanations and proposed improvements

| Observed or potential limitation | Possible explanation | Proposed improvement |
|---|---|---|
| Lower ranks for some satellite images, maps and forecasts | Training may favor other visual content types | Analyze performance by visual category and diversify or rebalance training examples |
| Some queries worsen after adaptation | Learned corrections may alter useful pretrained relationships | Add embedding-preservation regularization or use rank fusion between frozen and adapted models |
| Weak image-text alignment | Social-media captions may describe an event rather than the visible scene | Improve caption cleaning and filter weakly aligned training pairs |
| Semantically related examples treated as negatives | Standard InfoNCE treats other batch positions as negatives, including potentially related pairs | Investigate group-aware or multi-positive contrastive learning |
| Single paired-image ground truth | Several images may be relevant to the same query | Collect human relevance judgments and evaluate multi-relevance retrieval metrics |

These explanations are hypotheses motivated by the observed results, not established causal findings. The selected qualitative examples do not establish performance across entire visual categories. The proposed improvements have not been implemented or evaluated in this project.

Overall, residual adaptation provides a measurable average retrieval improvement, but its benefits are not uniform. A useful next step is to investigate how domain-specific retrieval gains can be retained without sacrificing general-purpose visual capabilities.

## 7. Interactive application

The Gradio application provides four tabs:

| Tab | Functionality |
|---|---|
| Image Search | Natural-language queries, configurable top-K and side-by-side frozen/adapted results with original captions, event names and similarity scores |
| Experimental Results | Recall@K comparisons, per-configuration metrics and ablation figures |
| Qualitative Analysis | Top-5 success/failure counts and selected retrieval examples |
| About | Research objective, architectures, dataset and limitations |

Example queries:

- Flooded streets with submerged vehicles
- Collapsed buildings after an earthquake
- Wildfires destroying residential areas
- Emergency relief supplies

### Efficient inference

Both retrieval methods share a single pretrained CLIP backbone. Raw image features are encoded once and cached persistently. Normalized baseline embeddings and adapted embeddings form two searchable indexes. At query time, the text is encoded once and used to rank images in both spaces.

The interface reports query latency, the device and the number of indexed images. Query latency excludes initial model loading and index construction. Cosine similarity is a ranking score, not a calibrated probability; absolute similarity scores from the two embedding spaces are not directly comparable.

Application: [app/gradio_app.py](app/gradio_app.py) · Retrieval engine: [src/retrieval_engine.py](src/retrieval_engine.py).

## 8. Installation and usage

Run all commands from the repository root.

```bash
git clone https://github.com/disaster-response-ai/disaster-response-vlm.git
cd disaster-response-vlm
python -m venv .venv
```

Activate the environment:

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

Install dependencies (including the Hugging Face dataset download tools):

```bash
python -m pip install -r requirements.txt
python -m pip install datasets huggingface_hub
```

### Run the demo with existing results

Download the images referenced by the published test split:

```bash
python scripts/download_test_images.py
```

Keep the repository's existing split manifests under `data/splits/` so that the images match the published metrics and checkpoint. The image paths in `data/splits/test.csv` must resolve to local files. The expected raw-data directory is `data/raw/CrisisMMD_v2.0/`. If necessary, obtain the dataset from the source above and arrange the files in the expected directory structure.

The demo requires the main checkpoint at `checkpoints/best_model.pt` and the saved result files under `results/`. If these are not included in the repository checkout, obtain the checkpoint from the project team or regenerate the experimental artifacts using the steps below. The qualitative examples figure is optional for launching the app.

```bash
python app/gradio_app.py
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860).

The first launch may download pretrained weights and build the image-feature cache. Subsequent launches can reuse the saved cache. No retraining is necessary when the main checkpoint and experiment artifacts are available.

To compare live inference with the saved baseline and main seed-42 results, run:

```bash
python scripts/verify_inference.py
```

### Reproduce the experiments

For training reproduction (unlike the demo), obtain the full dataset including training and validation images. Use the committed split manifests for the published experiments. The full-dataset downloader is `scripts/download_crisismmd_hf.py`; verify that all image paths referenced by the manifests exist before caching features. If you instead wish to regenerate splits for a new preprocessing run, run:

```bash
python scripts/prepare_data.py --raw_dir data/raw/CrisisMMD_v2.0
```

Then cache the frozen CLIP features and train/evaluate the projection heads:

```bash
python scripts/cache_features.py
python scripts/run_experiments.py --seeds 42 43 44
python scripts/qualitative_analysis.py
```

The feature-caching and experiment scripts support CUDA, Apple MPS and CPU. The generated outputs include the selected main checkpoint, experiment-level metrics, training histories, ablation figures and paired-image rankings. If regenerated manifests differ from the committed manifests (for example due to unavailable source images), results may differ from the published table.

## 9. Repository structure

```text
disaster-response-vlm/
├── app/
│   └── gradio_app.py
├── configs/
│   └── config.yaml
├── data/
│   ├── splits/                 # Published manifests and statistics
│   ├── raw/                    # Local dataset (gitignored)
│   └── features/               # Cached training features (gitignored)
├── scripts/
│   ├── download_crisismmd_hf.py
│   ├── download_test_images.py
│   ├── verify_inference.py
│   ├── prepare_data.py
│   ├── cache_features.py
│   ├── run_experiments.py
│   └── qualitative_analysis.py
├── src/
│   ├── data/                   # Dataset, cleaning and duplicate grouping
│   ├── models/                 # CLIP, residual heads, loss, checkpointing
│   ├── evaluation/             # Retrieval metrics
│   ├── inference.py
│   ├── retrieval_engine.py
│   └── train.py
├── checkpoints/                # Trained heads / checkpoints
├── results/
│   ├── figures/
│   ├── metrics/
│   └── qualitative/
├── docs/
├── requirements.txt
└── README.md
```

## 10. Limitations and future work

- Social-media captions can be noisy, ambiguous or only loosely related to image content.
- Paired-image Recall@K does not capture all semantically relevant images.
- Domain adaptation may weaken general-purpose retrieval, especially for certain maps, satellite images and forecasting graphics.

In addition to the targeted improvements discussed in Section 6, event-held-out evaluation could test generalization to entirely unseen disasters. Retrieved content should be verified by human analysts; the prototype is not an autonomous emergency-response system.
