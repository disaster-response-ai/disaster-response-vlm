
from pathlib import Path
import textwrap
import re
import html

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(
    ROOT / "results/qualitative/test_rankings.csv"
)

improved = df[
    (df["rank_baseline"] > 5) &
    (df["rank_adapted"] <= 5)
].nlargest(2, "rank_change")

worsened = df[
    (df["rank_baseline"] <= 5) &
    (df["rank_adapted"] > 5)
].nsmallest(2, "rank_change")

examples = pd.concat([improved, worsened])

fig = plt.figure(figsize=(10, 10.5), facecolor="white")

gs = fig.add_gridspec(
    8, 3,
    height_ratios=[0.35, 1.4] * 4,
    hspace=0.25,
    wspace=0.08
)

for i, (_, row) in enumerate(examples.iterrows()):

    success = i < 2
    color = "#087F5B" if success else "#C0392B"

    # Clean the query for display only
    query = html.unescape(str(row["query"]))
    query = re.sub(r"https?://\S+", "", query)
    query = " ".join(query.split())

    heading = fig.add_subplot(gs[2*i, :])
    heading.axis("off")

    heading.text(
        0, 0.9,
        f"({'abcd'[i]}) "
        f"{'Improvement' if success else 'Failure'} | "
        f"Ground-truth rank: "
        f"{row['rank_baseline']} → {row['rank_adapted']}",
        color=color,
        fontsize=10,
        fontweight="bold",
        va="top"
    )

    heading.text(
        0, 0.4,
        textwrap.fill(query, width=110),
        fontsize=9,
        va="top"
    )

    paths = [
        row["correct_image"],
        row["top5_baseline"].split(" | ")[0],
        row["top5_adapted"].split(" | ")[0]
    ]

    titles = [
        "Paired ground-truth image",
        "Frozen CLIP: top-1",
        "Adapted CLIP: top-1"
    ]

    for j, (path, title) in enumerate(zip(paths, titles)):

        ax = fig.add_subplot(gs[2*i+1, j])

        with Image.open(ROOT / path) as image:
            image = ImageOps.pad(
                image.convert("RGB"),
                (450, 270),
                color="white"
            )
            ax.imshow(image)

        ax.set_title(title, fontsize=9)
        ax.axis("off")

fig.suptitle(
    "Qualitative analysis of disaster-image retrieval",
    fontsize=15,
    fontweight="bold",
    y=0.99
)

fig.subplots_adjust(
    top=0.95,
    bottom=0.02,
    left=0.02,
    right=0.98
)

output = ROOT / "results/figures/qualitative_examples.png"

plt.savefig(output, dpi=300, bbox_inches="tight")
plt.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
plt.close()

print(f"Saved: {output}")
