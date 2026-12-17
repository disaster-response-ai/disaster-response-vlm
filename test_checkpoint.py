
import torch
import os

from src.models.adapted_clip import AdaptedCLIP
from src.models.checkpoint import save_checkpoint, load_checkpoint

device = "mps" if torch.backends.mps.is_available() else "cpu"

# Create model and optimizer
model = AdaptedCLIP(device=device)

optimizer = torch.optim.AdamW(
    list(model.image_projection.parameters()) +
    list(model.text_projection.parameters()),
    lr=1e-4,
    weight_decay=0.01
)

# Simulate a training update
images = torch.randn(4, 3, 224, 224).to(device)
texts = ["flood", "fire", "earthquake", "storm"]

image_embeddings, text_embeddings = model(images, texts)

loss = (image_embeddings - text_embeddings).pow(2).mean()
loss.backward()
optimizer.step()

# Save checkpoint
path = "checkpoints/test_checkpoint.pt"

save_checkpoint(
    model,
    optimizer,
    epoch=3,
    loss=0.5,
    path=path,
    val_recall=0.8
)

# Get reference embeddings
model.eval()
with torch.no_grad():
    expected, _ = model(images, texts)

# Create a fresh model
new_model = AdaptedCLIP(device=device)

# Load checkpoint
new_model, checkpoint = load_checkpoint(
    new_model,
    path,
    device=device
)

new_model.eval()

with torch.no_grad():
    actual, _ = new_model(images, texts)

# Verify restored embeddings
assert torch.allclose(expected, actual, atol=1e-5)

assert checkpoint["epoch"] == 3
assert checkpoint["val_recall"] == 0.8

print("Checkpoint round-trip test passed!")
print("Saved and restored embeddings match.")

os.remove(path)
