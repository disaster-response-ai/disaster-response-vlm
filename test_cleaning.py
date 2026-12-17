
import tempfile
from pathlib import Path

import pandas as pd
from PIL import Image

from src.data.cleaning import clean_image_text_pairs


with tempfile.TemporaryDirectory() as temp_dir:
    folder = Path(temp_dir)

    image_path = folder / "valid.png"
    Image.new("RGB", (100, 100), "red").save(image_path)

    df = pd.DataFrame({
        "image_path": [
            str(image_path),
            str(image_path),
            str(image_path),
            str(folder / "missing.png")
        ],
        "text": [
            "Flooded streets with submerged vehicles",
            "",
            None,
            "Collapsed buildings after an earthquake"
        ]
    })

    result = clean_image_text_pairs(df)

    print(result)
    assert len(result) == 1
    assert result.iloc[0]["text"] == (
        "Flooded streets with submerged vehicles"
    )

    print("Cleaning test passed!")
