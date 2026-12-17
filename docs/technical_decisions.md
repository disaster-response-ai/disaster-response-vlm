# Technical Decisions — Disaster Response VLM

## Decision 1: Model Architecture

**Status:** Accepted

**Backbone:** OpenAI CLIP ViT-B/32.

**Architecture:**
- Frozen pretrained image encoder.
- Frozen pretrained text encoder.
- Separate trainable two-layer MLP projection heads for images and text.
- Each projection head uses Linear → GELU → Linear.
- Hidden dimension: 512.
- Output dimension: 512.
- L2-normalized embeddings.
- Cosine similarity for retrieval.

**Rationale:**
This architecture enables lightweight domain adaptation while preserving pretrained visual and textual representations. It limits trainable parameters and is suitable for the project's computational constraints.

**Experiment:** Compare frozen CLIP against the adapted model using identical held-out evaluation data.


## Decision 2: Contrastive Learning Strategy

**Status:** Accepted

**Loss:** Symmetric InfoNCE.

**Temperature ablation:** 0.03, 0.07 and 0.10.

**Default temperature:** 0.07.

**Negative sampling:** In-batch negatives.

**Rationale:**
Symmetric InfoNCE optimizes both image-to-text and text-to-image alignment. Temperature ablation evaluates how the sharpness of the contrastive objective affects retrieval performance.

**Evaluation:**
Compare Recall@1, Recall@5 and Recall@10 on the same held-out test set. Keep all experimental settings identical except temperature.

## Decision 3: Optimizer and Learning Rate

**Status:** Accepted

- Optimizer: AdamW
- Learning rate: 1e-4
- Weight decay: 0.01
- Learning-rate ablation: Not included initially.

**Rationale:**
AdamW provides adaptive optimization with decoupled weight decay. A learning rate of 1e-4 is selected as the initial configuration for training the lightweight projection heads.

Learning-rate experiments may be introduced if training instability or poor convergence is observed.

## Decision 4 — Batch Size

- Batch size: 32.
- Provides 31 in-batch negative examples per image-text pair.
- If MPS runs out of memory, reduce batch size to 16.
- No batch-size ablation will be performed initially.

**Rationale:** Batch size 32 offers a reasonable balance between contrastive learning effectiveness, computational cost, and available hardware memory.

## Decision 5 — Training Duration and Checkpoint Selection

- Maximum epochs: 10.
- Evaluate validation performance after every epoch.
- Selection metric: Recall@5.
- Save the checkpoint with the best validation Recall@5.
- Early stopping patience: 3 epochs without improvement.
- Keep the test set untouched until final evaluation.

**Rationale:** Validation Recall@5 measures retrieval quality directly and helps prevent overfitting. Early stopping avoids unnecessary training.

## Decision 6A — Dataset Split

- Training: 70%
- Validation: 15%
- Test: 15%
- Split at the image/group level, not at the individual text-row level.
- Use a fixed random seed for reproducibility.
- Keep the test set untouched until final evaluation.

**Rationale:** This provides sufficient training data while reserving independent validation and test sets for model selection and final evaluation.

## Decision 6B — Duplicate Detection

- SHA-256 hashing for exact duplicate detection.
- Perceptual hashing (pHash) for near-duplicate detection.
- Initial pHash Hamming distance threshold: 6/64.
- Images connected by duplicate matches receive the same group_id.
- Duplicate groups must remain within a single dataset split.
- Detected near-duplicates should be inspected to identify false positives.

**Rationale:** Prevent data leakage between training, validation and test sets while preserving distinct images that contain useful information.

## Decision 6C — Image-Text Pair Filtering

Use conservative filtering to preserve useful disaster-related information.

- Remove missing images and missing text.
- Remove empty captions.
- Remove corrupted or unreadable images.
- Remove clearly irrelevant image-text associations.
- Preserve short but meaningful descriptions.
- Preserve original text, including hashtags, URLs, emojis and spelling variations.
- Flag ambiguous associations for manual review.
- Do not automatically rewrite or generate captions.

**Rationale:** Conservative filtering reduces unusable training examples without unnecessarily discarding potentially valuable social-media information.