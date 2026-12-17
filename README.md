# AI-Powered Disaster Response Image Retrieval Using Vision-Language Transformers

## 1. Project Overview

Natural disasters generate large amounts of visual information through social media, news platforms and other online sources. These images can contain valuable information about infrastructure damage, affected populations and emergency situations.

However, finding relevant images efficiently is challenging. Traditional image retrieval systems often rely on visual similarity or exact keyword matching, which may fail when users describe the meaning or context of an image.

This project investigates the use of **Vision-Language Models (VLMs)** to improve disaster-related image retrieval.

We use **CLIP (Contrastive Language-Image Pre-training)**, a pretrained vision-language model that maps images and text into a shared semantic embedding space. This allows users to retrieve images using natural-language queries.

### Research Question

**Can lightweight contrastive adaptation of pretrained vision-language Transformers improve disaster-image retrieval over frozen pretrained representations?**

### Project Objectives

- Implement a text-to-image retrieval system for disaster-related images.
- Establish a baseline using pretrained CLIP without additional training.
- Adapt CLIP using lightweight contrastive learning.
- Compare frozen and adapted representations using retrieval metrics.
- Analyze retrieval examples and model limitations.
- Develop an interactive demonstration.

---

## 2. Dataset: CrisisMMD

**Status: TODO — data pipeline and dataset integration.**

The project uses the CrisisMMD dataset, a multimodal collection of social-media images and associated textual information from seven natural disasters.

The dataset provides image-text associations and humanitarian annotations relevant to disaster-related information retrieval.

Planned dataset preparation:
- Download and inspect the dataset.
- Identify usable image-text pairs.
- Remove missing, corrupted or irrelevant samples.
- Detect exact and near-duplicate images.
- Create training, validation and test splits.
- Preserve group-level separation to reduce data leakage.

### Planned Dataset Split

| Split | Proportion | Purpose |
|---|---:|---|
| Training | 70% | Train projection heads |
| Validation | 15% | Monitor performance and select checkpoints |
| Test | 15% | Final evaluation |

**Implementation and final dataset statistics: TODO.**

---

## 3. Model Architecture

This section documents the implemented model architecture.

### 3.1 CLIP: Shared Vision-Language Representation

Our implementation uses **CLIP ViT-B/32**, a pretrained vision-language model.

CLIP contains two independent encoders:

1. **Image Encoder:** A Vision Transformer (ViT) that processes an image and produces a numerical representation of its visual content.
2. **Text Encoder:** A Transformer that processes a natural-language description and produces a numerical representation of its semantic meaning.

Both encoders map their inputs into a shared embedding space.

This allows image and text representations to be compared using cosine similarity.

Implementation details:

| Parameter | Value |
|---|---|
| Library | OpenCLIP |
| Architecture | `ViT-B-32-quickgelu` |
| Pretrained weights | `openai` |
| Embedding dimension | 512 |
| Image preprocessing | OpenCLIP preprocessing |
| Device | Apple MPS when available, otherwise CPU |

### 3.2 Baseline: Frozen CLIP

The baseline uses pretrained CLIP without additional training.

The retrieval process is:

1. Encode images using the pretrained image encoder.
2. Encode text queries using the pretrained text encoder.
3. Normalize both embeddings.
4. Calculate cosine similarity.
5. Rank images according to their similarity with the query.

The similarity is calculated as:

\[
s(I,T)=\frac{z_I\cdot z_T}
{\|z_I\|\|z_T\|}
\]

where:
- \(I\) represents an image.
- \(T\) represents a text query.
- \(z_I\) is the image embedding.
- \(z_T\) is the text embedding.

**No pretrained model parameters are updated in the baseline.**

Implemented in: `src/models/clip_model.py`

### 3.3 Adapted CLIP: Lightweight Contrastive Adaptation

The adapted model introduces two trainable projection heads while keeping the original CLIP encoders frozen.

The architecture consists of:

- Frozen CLIP image encoder.
- Frozen CLIP text encoder.
- Trainable image projection head.
- Trainable text projection head.

Each projection head is a two-layer MLP:

\[
\text{Linear}(512,512)
\rightarrow \text{GELU}
\rightarrow \text{Linear}(512,512)
\]

The two projection heads are independent.

They transform the original CLIP representations into adapted embeddings of dimension 512.

The resulting embeddings are L2-normalized before similarity computation.

**Why use projection heads?**

This approach allows the model to learn task-specific representations for disaster-related retrieval without fine-tuning the entire pretrained CLIP model.

It reduces the number of trainable parameters and computational requirements while preserving the original encoders.

Implemented in: `src/models/adapted_clip.py`

---

## 4. Contrastive Learning

The adapted model uses a symmetric version of the **InfoNCE contrastive loss**.

The objective is to bring matching image-text pairs closer together in the embedding space while pushing non-matching pairs apart.

For a batch of \(N\) image-text pairs, the similarity matrix is:

\[
S_{ij}=\frac{z_i^I\cdot z_j^T}{\tau}
\]

where:
- \(z_i^I\) is the normalized image embedding.
- \(z_j^T\) is the normalized text embedding.
- \(\tau\) is the temperature parameter.

The diagonal elements represent matching image-text pairs. The other elements represent in-batch negative pairs.

The loss is calculated in both directions.

**Image-to-text:**

\[
\mathcal{L}_{I\rightarrow T}=CE(S,y)
\]

**Text-to-image:**

\[
\mathcal{L}_{T\rightarrow I}=CE(S^\top,y)
\]

The final objective is:

\[
\mathcal{L}=
\frac{
\mathcal{L}_{I\rightarrow T}
+
\mathcal{L}_{T\rightarrow I}
}{2}
\]

Here, \(CE\) represents cross-entropy loss and \(y\) contains the matching diagonal indices.

This encourages the model to retrieve the correct text from an image and the correct image from a text query.

Implemented in: `src/models/loss.py`

### Temperature Experiments

The configuration defines three planned temperature values:

| Experiment | Temperature |
|---|---:|
| 1 | 0.03 |
| 2 | 0.07 |
| 3 | 0.10 |

The default training temperature is 0.07.

**Temperature ablation experiments: TODO.**

---

## 5. Training Pipeline

### 5.1 Training Configuration

The current training configuration is stored in `configs/config.yaml`.

| Parameter | Value |
|---|---:|
| Backbone | CLIP ViT-B/32 |
| Embedding dimension | 512 |
| Projection dimension | 512 |
| Trainable components | Projection heads only |
| Batch size | 32 |
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Weight decay | 0.01 |
| Maximum epochs | 10 |
| Early stopping patience | 3 |
| Default temperature | 0.07 |
| Loss | Symmetric InfoNCE |

### 5.2 Training Procedure

For every training batch:

1. Load images and corresponding text descriptions.
2. Encode images using the frozen CLIP image encoder.
3. Encode text using the frozen CLIP text encoder.
4. Pass both representations through their respective projection heads.
5. Normalize the resulting embeddings.
6. Calculate symmetric InfoNCE loss.
7. Backpropagate the loss through the projection heads.
8. Update projection-head parameters using AdamW.

The pretrained CLIP encoders remain frozen throughout training.

### 5.3 Validation and Checkpoint Selection

After each epoch, the model is evaluated on the validation dataset.

The training loop monitors Recall@1, Recall@5 and Recall@10.

The best checkpoint is selected using validation Recall@5.

Early stopping is triggered when Recall@5 does not improve for three consecutive epochs.

The checkpoint stores:
- Image projection-head weights.
- Text projection-head weights.
- Optimizer state.
- Training epoch.
- Training loss.
- Validation Recall@5.

After training, the best checkpoint is restored.

The test dataset is not used for model selection.

Implemented in: `src/train.py` and `src/models/checkpoint.py`

---

## 6. Inference and Retrieval

The inference module supports both the frozen baseline and the adapted model.

### Image Indexing

Instead of encoding every image for every query, the system can compute image embeddings in advance.

`build_image_index()`:
- Takes a collection of image paths.
- Loads and preprocesses images.
- Encodes them in batches.
- Stores their embeddings and corresponding paths.

### Text-to-Image Retrieval

`retrieve_images()`:
1. Receives a natural-language query.
2. Encodes the query using the model's text encoder.
3. Applies the text projection head when using the adapted model.
4. Computes similarity against the precomputed image embeddings.
5. Ranks images by similarity.
6. Returns the top K results with their similarity scores.

### Main Inference Functions

| Function | Purpose |
|---|---|
| `build_image_index()` | Creates image embeddings |
| `retrieve_images()` | Retrieves images for a text query |
| `load_adapted_model()` | Loads the adapted model and checkpoint |

Implemented in: `src/inference.py`

---

## 7. Evaluation

**Status: TODO — final evaluation on CrisisMMD.**

The project will compare:

- Frozen pretrained CLIP.
- Adapted CLIP with trained projection heads.

Both models will be evaluated on the same held-out test set.

Planned metrics:

- **Recall@1:** Correct image appears first.
- **Recall@5:** Correct image appears among the five highest-ranked results.
- **Recall@10:** Correct image appears among the ten highest-ranked results.

Additional planned analysis:
- Qualitative retrieval examples.
- Relevant and irrelevant retrieved images.
- Comparison of baseline and adapted results.
- Temperature ablation.
- Training-data-size ablation.
- Error analysis.

Final results, plots and conclusions: **TODO.**

---

## 8. Interactive Demonstration

**Status: TODO.**

Planned application: Gradio-based text-to-image retrieval interface.

The application should allow users to:
1. Enter a natural-language disaster-related query.
2. Select the retrieval model.
3. Retrieve the most relevant images.
4. View ranked images and similarity scores.

Application implementation: `app/gradio_app.py`

---

## 9. Project Structure

```text
disaster-response-vlm/
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── splits/
│   └── test_images/
│
├── src/
│   ├── models/
│   │   ├── __init__.py
│   │   ├── clip_model.py
│   │   ├── adapted_clip.py
│   │   ├── loss.py
│   │   └── checkpoint.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py
│   │   ├── splitting.py
│   │   ├── duplicates.py
│   │   └── cleaning.py
│   │
│   ├── evaluation/
│   │   └── metrics.py
│   │
│   ├── inference.py
│   └── train.py
│
├── app/
│   └── gradio_app.py
│
├── configs/
│   └── config.yaml
│
├── checkpoints/
├── results/
│   ├── figures/
│   └── metrics/
│
├── notebooks/
├── requirements.txt
└── README.md
```

---

## 10. Installation

### Clone the Repository

```bash
git clone https://github.com/disaster-response-ai/disaster-response-vlm.git

cd disaster-response-vlm
```

### Create a Virtual Environment

```bash
python -m venv .venv

source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

The implementation automatically uses Apple Silicon MPS when available and otherwise falls back to CPU.

---

## 11. Current Implementation and Tests

The model and training components have been tested independently using synthetic data.

| Component | Verification |
|---|---|
| Frozen CLIP | Image and text encoding |
| Adapted CLIP | Projection-head gradient flow |
| Frozen encoders | Confirmed that CLIP parameters remain frozen |
| InfoNCE loss | Loss calculation and gradient propagation |
| Checkpointing | Saving and restoring projection-head weights |
| Retrieval metrics | Synthetic Recall@K calculation |
| Inference | Baseline and adapted inference functions |
| Training | Synthetic end-to-end training loop |
| Configuration | YAML loading and training imports |

### Synthetic Training Test

The complete training loop was executed using a small synthetic dataset.

It successfully demonstrated:
- Forward and backward propagation.
- Projection-head optimization.
- Validation metric calculation.
- Checkpoint saving.
- Early stopping.
- Restoration of the best checkpoint.

**Important:** These synthetic tests verify software functionality only. Their retrieval metrics are not representative of performance on CrisisMMD.

Real-dataset training and evaluation remain necessary before drawing conclusions about the research question.

---

## 12. Limitations and Intended Use

CLIP is pretrained on general image-text data and may not fully understand disaster-specific terminology or context.

Keeping the encoders frozen limits how much the original representations can adapt.

Retrieval quality also depends on the quality of the image-text associations in the dataset.

The system is intended as a research prototype for visual information retrieval.

It is not an autonomous emergency response system. Retrieved images require human interpretation and verification and should not be used to make automated emergency decisions.

---

## 13. Repository

**GitHub:** https://github.com/disaster-response-ai/disaster-response-vlm

**Project:** AI-Powered Disaster Response Image Retrieval Using Vision-Language Transformers

**Research focus:** Lightweight contrastive adaptation of pretrained vision-language Transformers for disaster-image retrieval.