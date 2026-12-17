
from pathlib import Path
import tempfile

import pandas as pd
from PIL import Image

from src.data.duplicates import detect_duplicate_groups


with tempfile.TemporaryDirectory() as temp_dir:
    folder = Path(temp_dir)

    # Original image
    original = Image.new("RGB", (256, 256), "red")
    original_path = folder / "original.png"
    original.save(original_path)

    # Exact copy
    exact_path = folder / "exact_copy.png"
    original.save(exact_path)

    # Resized copy
    resized_path = folder / "resized.png"
    original.resize((128, 128)).save(resized_path)

    df = pd.DataFrame({
        "image_path": [
            str(original_path),
            str(exact_path),
            str(resized_path)
        ]
    })

    result = detect_duplicate_groups(df)

    print(result[["image_path", "group_id"]])

    assert result["group_id"].nunique() == 1

    print("Duplicate detection test passed!")
