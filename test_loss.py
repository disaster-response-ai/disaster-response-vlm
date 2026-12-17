
import torch
from src.models.loss import symmetric_info_nce

# Test 1: Matching embeddings should produce low loss
images = torch.eye(4, requires_grad=True)
texts = torch.eye(4, requires_grad=True)

loss = symmetric_info_nce(images, texts)

print("Matching loss:", loss.item())

# Test 2: Loss should be finite
assert torch.isfinite(loss)

# Test 3: Gradients should propagate
loss.backward()

assert images.grad is not None
assert texts.grad is not None

# Test 4: Different temperatures should work
for temperature in [0.03, 0.07, 0.10]:
    result = symmetric_info_nce(
        images.detach(),
        texts.detach(),
        temperature=temperature
    )
    assert torch.isfinite(result)

print("All InfoNCE tests passed!")
