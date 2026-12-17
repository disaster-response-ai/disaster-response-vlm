"""
Load CrisisMMD v2.0 into the DataFrame format the rest of the project uses.

Expected layout after extracting CrisisMMD_v2.0.tar.gz:

    <root>/
        annotations/<event>_final_data.tsv   (one file per disaster)
        data_image/<event>/<date>/<tweet_id>_<n>.jpg

Output columns:
    image_path  absolute path to the image
    text        original tweet text (not rewritten)
    tweet_id    tweet identifier (one tweet can have several images)
    image_id    image identifier
    event       disaster name
    text_info   "informative" / "not_informative"
    image_info  "informative" / "not_informative"
"""

import re
from pathlib import Path

import pandas as pd


def find_crisismmd_root(path):
    """Accept either the CrisisMMD root or a folder that contains it."""
    path = Path(path).expanduser().resolve()

    if (path / "annotations").is_dir():
        return path

    for candidate in sorted(path.glob("*")):
        if (candidate / "annotations").is_dir():
            return candidate

    raise FileNotFoundError(
        f"No 'annotations' folder found in {path} or its subfolders. "
        "Point --raw_dir at the extracted CrisisMMD_v2.0 folder."
    )


def load_crisismmd(raw_dir, informative_only=True):
    """
    Read every annotation TSV and return one row per image-text pair.

    informative_only: keep only pairs where both the text and the image
    were labelled "informative" by CrisisMMD annotators. This is the
    filter for "clearly irrelevant image-text associations" (Decision 6C).
    """
    root = find_crisismmd_root(raw_dir)
    tsv_files = sorted((root / "annotations").glob("*.tsv"))

    if not tsv_files:
        raise FileNotFoundError(f"No .tsv files in {root / 'annotations'}")

    frames = []

    for tsv in tsv_files:
        df = pd.read_csv(
            tsv,
            sep="\t",
            dtype=str,
            quoting=3,  # csv.QUOTE_NONE: tweets contain stray quotes
            keep_default_na=False,
            na_values=[""],
        )
        df["event"] = re.sub(r"_final_data$", "", tsv.stem)
        frames.append(df)

    df = pd.concat(frames, ignore_index=True)

    required = {"tweet_id", "image_id", "tweet_text", "image_path"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Annotation files are missing columns {missing}. "
            f"Found: {list(df.columns)}"
        )

    df = df.rename(columns={"tweet_text": "text"})
    df["image_path"] = df["image_path"].map(
        lambda p: str(root / p) if isinstance(p, str) else p
    )

    n_before = len(df)

    if informative_only:
        if not {"text_info", "image_info"} <= set(df.columns):
            raise ValueError("text_info / image_info columns not found.")
        df = df[
            (df["text_info"] == "informative")
            & (df["image_info"] == "informative")
        ]

    keep = [
        "image_path", "text", "tweet_id", "image_id", "event",
        "text_info", "image_info",
    ]
    df = df[[c for c in keep if c in df.columns]]
    df = df.drop_duplicates(subset=["image_id"]).reset_index(drop=True)

    print(
        f"Loaded {n_before} rows from {len(tsv_files)} events; "
        f"{len(df)} kept after informative filter."
    )

    return df


def normalize_tweet(text):
    """Normalized form used only to detect retweets / copied tweets."""
    text = str(text).lower()
    text = re.sub(r"^rt\s+@\w+:?", " ", text)   # retweet prefix
    text = re.sub(r"https?://\S+", " ", text)   # URLs
    text = re.sub(r"@\w+", " ", text)           # mentions
    text = re.sub(r"[^a-z0-9#\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()
