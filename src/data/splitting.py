
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def create_splits(df, group_col="group_id", random_state=42):
    """
    Split dataset into 70% train, 15% validation, 15% test.

    All rows belonging to the same group stay in one split.
    For example, multiple captions or duplicate images can share a group_id.
    """

    if group_col not in df.columns:
        raise ValueError(f"Missing grouping column: {group_col}")

    if df[group_col].isna().any():
        raise ValueError(f"Missing values found in {group_col}")

    # First split: 70% train, 30% temporary
    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.30,
        random_state=random_state
    )

    train_idx, temp_idx = next(
        first_split.split(df, groups=df[group_col])
    )

    train_df = df.iloc[train_idx].copy()
    temp_df = df.iloc[temp_idx].copy()

    # Second split: 15% validation, 15% test
    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=random_state
    )

    val_idx, test_idx = next(
        second_split.split(temp_df, groups=temp_df[group_col])
    )

    val_df = temp_df.iloc[val_idx].copy()
    test_df = temp_df.iloc[test_idx].copy()

    return train_df, val_df, test_df
