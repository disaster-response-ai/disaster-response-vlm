
from src.retrieval_engine import RetrievalEngine

engine = RetrievalEngine(limit=16)

results = engine.search(
    "Buildings destroyed by a natural disaster",
    top_k=3
)

for model in ["baseline", "adapted"]:
    print(f"\n{model.upper()}")

    for result in results[model]:
        print(
            result["rank"],
            round(result["similarity"], 4),
            result["image_path"]
        )

print(f"\nLatency: {results['latency_ms']:.2f} ms")
