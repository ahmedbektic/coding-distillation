import json
import urllib.request

res = urllib.request.urlopen("http://127.0.0.1:11434/api/tags")
data = json.loads(res.read())
distill_models = [m for m in data.get("models", []) if "distill" in m["name"]]

print(f"Total registered distillation models in Ollama: {len(distill_models)}\n")
print(f"{'Model Name':<45} {'Size (GB)':<10}")
print("="*60)
for m in sorted(distill_models, key=lambda x: x["name"]):
    size_gb = round(m["size"] / 1024**3, 2)
    print(f"{m['name']:<45} {size_gb:<10}")
