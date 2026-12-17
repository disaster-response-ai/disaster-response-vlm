
import pandas as pd
from pathlib import Path
from PIL import Image


def clean_image_text_pairs(
    df,
    image_col="image_path",
    text_col="text"
):
    """
    Conservatively clean image-text pairs.

    Removes missing images, missing/empty text,
    corrupted images and clearly unusable pairs.
    Preserves original text.
    """

    cleaned = df.copy()

    # Remove missing paths and text
    cleaned = cleaned.dropna(subset=[image_col, text_col])

    # Remove empty or whitespace-only text
    cleaned = cleaned[
        cleaned[text_col].astype(str).str.strip().ne("")
    ].copy()

    # Verify image files are readable
    valid_indices = []

    for index, row in cleaned.iterrows():
        image_path = Path(str(row[image_col]))

        if not image_path.is_file():
            continue

        try:
            with Image.open(image_path) as image:
                image.verify()
            valid_indices.append(index)

        except Exception:
            continue

    cleaned = cleaned.loc[valid_indices].copy()

    # Preserve the original text; do not rewrite captions.
    cleaned = cleaned.reset_index(drop=True)

    return cleaned
