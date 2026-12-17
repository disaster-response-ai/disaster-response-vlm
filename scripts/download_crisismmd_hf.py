import argparse
from pathlib import Path
from datasets import Image, concatenate_datasets, load_dataset

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="data/raw/CrisisMMD_v2.0")
    p.add_argument("--config", default="informative")
    args = p.parse_args()
    out = Path(args.out_dir)
    (out / "annotations").mkdir(parents=True, exist_ok=True)
    print("Downloading QCRI/CrisisMMD from Hugging Face (~2 GB)...")
    ds = load_dataset("QCRI/CrisisMMD", args.config)
    label_names = ds[list(ds.keys())[0]].features["label"].names
    ds = concatenate_datasets([ds[s] for s in ds.keys()])
    ds = ds.cast_column("image", Image(decode=False))
    print(f"{len(ds)} image-text pairs")
    rows_by_event, seen = {}, set()
    for i, ex in enumerate(ds):
        if ex["image_id"] in seen:
            continue
        seen.add(ex["image_id"])
        rel_path = ex["image_path"]
        target = out / rel_path
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            img = ex["image"]
            if img.get("bytes"):
                target.write_bytes(img["bytes"])
            elif img.get("path"):
                target.write_bytes(Path(img["path"]).read_bytes())
            else:
                continue
        label = ex["label"]
        label = label_names[label] if isinstance(label, int) else label
        text = " ".join(str(ex["tweet_text"]).split())
        rows_by_event.setdefault(ex["event_name"], []).append({
            "tweet_id": str(ex["tweet_id"]), "image_id": str(ex["image_id"]),
            "text_info": label, "image_info": label,
            "tweet_text": text, "image_path": rel_path})
        if i % 2000 == 0:
            print(f"  {i}/{len(ds)}")
    for event, rows in rows_by_event.items():
        cols = list(rows[0])
        with open(out / "annotations" / f"{event}_final_data.tsv", "w", encoding="utf-8") as f:
            f.write("\t".join(cols) + "\n")
            for r in rows:
                f.write("\t".join(str(r[c]) for c in cols) + "\n")
        print(f"  {event}: {len(rows)} pairs")
    print(f"Done. CrisisMMD written to {out}/")

if __name__ == "__main__":
    main()
