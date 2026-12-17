
import hashlib
from pathlib import Path

import imagehash
import pandas as pd
from PIL import Image


class BKTree:
    """Efficiently find perceptual hashes within a Hamming distance."""

    def __init__(self):
        self.root = None

    def add(self, value, image_id):
        if self.root is None:
            self.root = {
                "value": value,
                "ids": [image_id],
                "children": {}
            }
            return

        node = self.root

        while True:
            distance = value - node["value"]

            if distance == 0:
                node["ids"].append(image_id)
                return

            if distance not in node["children"]:
                node["children"][distance] = {
                    "value": value,
                    "ids": [image_id],
                    "children": {}
                }
                return

            node = node["children"][distance]

    def search(self, value, threshold):
        matches = []

        if self.root is None:
            return matches

        stack = [self.root]

        while stack:
            node = stack.pop()
            distance = value - node["value"]

            if distance <= threshold:
                matches.extend(node["ids"])

            lower = distance - threshold
            upper = distance + threshold

            for edge, child in node["children"].items():
                if lower <= edge <= upper:
                    stack.append(child)

        return matches


class UnionFind:
    def __init__(self, size):
        self.parent = list(range(size))

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a, b):
        root_a = self.find(a)
        root_b = self.find(b)

        if root_a != root_b:
            self.parent[root_b] = root_a


def sha256_file(image_path):
    """Calculate SHA-256 hash without loading the entire file into memory."""
    digest = hashlib.sha256()

    with open(image_path, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            digest.update(chunk)

    return digest.hexdigest()


def detect_duplicate_groups(
    df,
    image_col="image_path",
    phash_threshold=6
):
    """
    Add a group_id column to a dataframe.

    Exact duplicates are detected using SHA-256.
    Near-duplicates are detected using perceptual hashing.
    All rows referencing the same image receive the same group_id.
    """

    if image_col not in df.columns:
        raise ValueError(f"Missing column: {image_col}")

    result = df.copy()

    if result[image_col].isna().any():
        raise ValueError("Missing image paths found.")

    image_paths = result[image_col].astype(str).unique().tolist()

    union_find = UnionFind(len(image_paths))
    sha_to_id = {}
    tree = BKTree()

    for image_id, image_path in enumerate(image_paths):

        path = Path(image_path)

        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")

        # Stage 1: Exact duplicate detection
        sha_hash = sha256_file(path)

        if sha_hash in sha_to_id:
            union_find.union(image_id, sha_to_id[sha_hash])
        else:
            sha_to_id[sha_hash] = image_id

        # Stage 2: Near-duplicate detection
        with Image.open(path) as image:
            perceptual_hash = imagehash.phash(image.convert("RGB"))

        previous_matches = tree.search(
            perceptual_hash,
            phash_threshold
        )

        for previous_id in previous_matches:
            union_find.union(image_id, previous_id)

        tree.add(perceptual_hash, image_id)

    # Assign the same group ID to connected duplicate images
    root_to_group = {}
    image_to_group = {}

    for image_id, image_path in enumerate(image_paths):
        root = union_find.find(image_id)

        if root not in root_to_group:
            root_to_group[root] = f"group_{len(root_to_group):06d}"

        image_to_group[image_path] = root_to_group[root]

    result["group_id"] = result[image_col].astype(str).map(image_to_group)

    return result
