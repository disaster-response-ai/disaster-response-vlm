"""
Build leak-free train/val/test splits from CrisisMMD.

Pipeline:
    load CrisisMMD (informative pairs)
    -> clean (missing / empty / corrupted)        src/data/cleaning.py
    -> image duplicate groups (SHA-256 + pHash)   src/data/duplicates.py
    -> merge groups that share a tweet or a near-identical tweet text
    -> 70/15/15 group split, seed 42              src/data/splitting.py
    -> val/test: one image per group, so every query has exactly one
       correct image (needed for Recall@K)

Run from the repository root:
    python scripts/prepare_data.py --raw_dir data/raw/CrisisMMD_v2.0
"""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.crisismmd import load_crisismmd, normalize_tweet  # noqa: E402
from src.data.cleaning import clean_image_text_pairs  # noqa: E402
from src.data.duplicates import detect_duplicate_groups  # noqa: E402
from src.data.splitting import create_splits  # noqa: E402


def merge_groups(df, key_columns):
    """Rows sharing any value in key_columns end up in one group."""
    parent = list(range(len(df)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for column in key_columns:
        first_row_for_value = {}
        for row, value in enumerate(df[column].tolist()):
            if value is None or value == "":
                continue
            if value in first_row_for_value:
                a, b = find(row), find(first_row_for_value[value])
                if a != b:
                    parent[a] = b
            else:
                first_row_for_value[value] = row

    roots = [find(i) for i in range(len(df))]
    root_to_id = {}
    return [
        root_to_id.setdefault(r, f"g{len(root_to_id):06d}") for r in roots
    ]


def to_repo_relative(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def one_per_group(df, seed):
    """Keep one random image-text pair per group (for val/test)."""
    return (
        df.sample(frac=1.0, random_state=seed)
        .drop_duplicates(subset=["group_id"])
        .sort_values("group_id")
        .reset_index(drop=True)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", default="data/raw/CrisisMMD_v2.0")
    parser.add_argument("--out_dir", default="data/splits")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--phash_threshold", type=int, default=6)
    parser.add_argument(
        "--all_pairs", action="store_true",
        help="Keep not-informative pairs too (default: informative only).",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Use only the first N pairs (quick debugging).",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}

    df = load_crisismmd(args.raw_dir, informative_only=not args.all_pairs)
    if args.limit:
        df = df.head(args.limit)
    stats["loaded_pairs"] = len(df)

    df = clean_image_text_pairs(df)
    stats["after_cleaning"] = len(df)
    print(f"After cleaning: {len(df)} pairs")

    print("Detecting duplicate images (this can take a few minutes)...")
    df = detect_duplicate_groups(
        df, phash_threshold=args.phash_threshold
    )
    df = df.rename(columns={"group_id": "image_group_id"})
    stats["image_groups"] = int(df["image_group_id"].nunique())
    stats["images_in_duplicate_groups"] = int(
        df.groupby("image_group_id")["image_path"]
        .transform("nunique").gt(1).sum()
    )

    df["text_norm"] = df["text"].map(normalize_tweet)
    df["group_id"] = merge_groups(
        df, ["image_group_id", "tweet_id", "text_norm"]
    )
    stats["final_groups"] = int(df["group_id"].nunique())
    print(
        f"{stats['image_groups']} image groups -> "
        f"{stats['final_groups']} groups after merging tweets/retweets"
    )

    train_df, val_df, test_df = create_splits(df, random_state=args.seed)

    # Sanity check: no group in two splits
    g_train, g_val, g_test = (
        set(train_df.group_id), set(val_df.group_id), set(test_df.group_id)
    )
    assert g_train.isdisjoint(g_val)
    assert g_train.isdisjoint(g_test)
    assert g_val.isdisjoint(g_test)

    stats["train_pairs"] = len(train_df)
    stats["train_groups"] = len(g_train)
    stats["val_pairs_before_one_per_group"] = len(val_df)
    stats["test_pairs_before_one_per_group"] = len(test_df)

    val_df = one_per_group(val_df, args.seed)
    test_df = one_per_group(test_df, args.seed)
    stats["val_pairs"] = len(val_df)
    stats["test_pairs"] = len(test_df)

    stats["events"] = {
        split: d["event"].value_counts().to_dict()
        for split, d in
        [("train", train_df), ("val", val_df), ("test", test_df)]
    }

    columns = [
        "image_path", "text", "group_id", "tweet_id", "image_id", "event",
    ]
    for name, d in [("train", train_df), ("val", val_df), ("test", test_df)]:
        d = d[columns].copy()
        # Store paths relative to the repo root so teammates can reuse
        # the CSVs if they extract CrisisMMD to the same place.
        d["image_path"] = d["image_path"].map(to_repo_relative)
        d.to_csv(out_dir / f"{name}.csv", index=False)

    with open(out_dir / "dataset_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(json.dumps({k: v for k, v in stats.items() if k != "events"},
                     indent=2))
    print(f"Saved splits to {out_dir}/")


if __name__ == "__main__":
    main()
