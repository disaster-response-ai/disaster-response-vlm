
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data/raw/CrisisMMD_v2.0"

df = pd.read_csv(ROOT / "data/splits/test.csv")
paths = df["image_path"].unique().tolist()


def download_image(path):
    target = ROOT / path

    if target.is_file() and target.stat().st_size > 0:
        return True

    relative_path = target.relative_to(OUT_DIR).as_posix()

    try:
        hf_hub_download(
            repo_id="QCRI/CrisisMMD",
            repo_type="dataset",
            filename=relative_path,
            local_dir=OUT_DIR,
        )
        return True

    except Exception as e:
        print(f"Failed: {relative_path}: {e}")
        return False


print(f"Downloading {len(paths)} test images...")

with ThreadPoolExecutor(max_workers=8) as executor:
    results = list(executor.map(download_image, paths))

print(f"Available images: {sum(results)}/{len(paths)}")
