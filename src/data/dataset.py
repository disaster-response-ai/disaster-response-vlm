# for Bhumi to resuse and expand!! 
# I've implemented the CLIP model and training pipeline. For integration, I need the processed dataset to provide a DataFrame with at least:

# - `image_path`: path to the image
# - `text`: associated social-media text
# - `group_id`: duplicate group identifier

# My Dataset class will return batches as `(images, texts)`:
# - Images: preprocessed tensors `[B, 3, 224, 224]` using CLIP preprocessing.
# - Texts: list of strings.

# Please keep the train/validation/test splits separate and provide the split DataFrames or manifests. The DataLoaders should use batch size 32 for training, with the validation loader not shuffled.

# Let me know if your dataset structure differs so we can align it before integration.

# from torch.utils.data import Dataset
# from PIL import Image


class DisasterDataset(Dataset):

    def __init__(
        self,
        dataframe,
        preprocess,
        image_col="image_path",
        text_col="text"
    ):
        self.dataframe = dataframe.reset_index(drop=True)
        self.preprocess = preprocess
        self.image_col = image_col
        self.text_col = text_col

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]

        image_path = row[self.image_col]
        text = str(row[self.text_col])

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = self.preprocess(image)

        return image, text
