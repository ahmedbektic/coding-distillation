import json
import urllib.request
import time

print("Testing generation on distill-qwen25-falcon3_1b:f16...")
t0 = time.time()
req = urllib.request.Request(
    "http://127.0.0.1:11434/api/generate",
    data=json.dumps({"model": "distill-qwen25-falcon3_1b:f16", "prompt": "def add(a, b):", "stream": False}).encode(),
    headers={"Content-Type": "application/json"}
)
res = urllib.request.urlopen(req, timeout=60)
data = json.loads(res.read())
print(f"Response received in {round(time.time() - t0, 2)}s:")
print(data["response"][:150])
