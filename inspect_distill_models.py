import urllib.request
import json

req = urllib.request.Request('http://127.0.0.1:11434/api/tags')
with urllib.request.urlopen(req) as resp:
    models = json.loads(resp.read().decode('utf-8'))['models']

distill_models = [m for m in models if m['name'].startswith('distill-')]
print(f'Total distill- models found: {len(distill_models)}')

for m in sorted(distill_models, key=lambda x: x['size']):
    name = m['name']
    size_gb = m['size'] / (1024**3)
    digest = m['digest'][:12]
    print(f'{name:42} | {size_gb:5.2f} GB ({m["size"]:11d} bytes) | {digest}')
