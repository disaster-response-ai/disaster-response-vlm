
from src.models.clip_model import FrozenCLIP

model = FrozenCLIP()

queries = [
    "flooded streets with submerged vehicles",
    "collapsed buildings after an earthquake",
    "wildfire destroying a forest"
]

text_embeddings = model.encode_text(queries)

print("Device:", model.device)
print("Text embeddings:", text_embeddings.shape)
print("Embedding norms:", text_embeddings.norm(dim=-1))
