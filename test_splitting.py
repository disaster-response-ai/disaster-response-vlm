
import pandas as pd

from src.data.splitting import create_splits


# 100 unique groups, with 2 rows per group
df = pd.DataFrame({
    "group_id": [f"group_{i}" for i in range(100) for _ in range(2)],
    "image": [f"image_{i}" for i in range(100) for _ in range(2)]
})

train, val, test = create_splits(df)

print("Train:", len(train), "rows")
print("Validation:", len(val), "rows")
print("Test:", len(test), "rows")

# Verify no group appears in multiple splits
train_groups = set(train.group_id)
val_groups = set(val.group_id)
test_groups = set(test.group_id)

assert train_groups.isdisjoint(val_groups)
assert train_groups.isdisjoint(test_groups)
assert val_groups.isdisjoint(test_groups)

print("No group leakage detected.")
