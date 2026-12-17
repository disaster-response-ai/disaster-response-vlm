
import torch
from src.models.adapted_clip import AdaptedCLIP
from src.models.loss import symmetric_info_nce

model = AdaptedCLIP()
model.train()

images = torch.randn(4, 3, 224, 224).to(model.device_name)

texts = [
    "flooded streets",
    "collapsed buildings",
    "wildfire in a forest",
    "damaged infrastructure"
]

image_embeddings, text_embeddings = model(images, texts)

loss = symmetric_info_nce(
    image_embeddings,
    text_embeddings,
    temperature=0.07
)

loss.backward()

# Check projection heads receive gradients
assert model.image_projection[0].weight.grad is not None
assert model.text_projection[0].weight.grad is not None

# Check CLIP remains frozen
assert all(
    param.grad is None
    for param in model.clip.parameters()
)

# Check CLIP stays in evaluation mode
assert not model.clip.training

print("Gradient flow test passed!")
print("CLIP remains frozen.")
print("Projection heads receive gradients.")
print("Device:", model.device_name)
