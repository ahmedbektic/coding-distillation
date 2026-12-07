import json
import urllib.request

try:
    with urllib.request.urlopen("http://127.0.0.1:11434/api/ps") as res:
        ps_data = json.loads(res.read())
        models = [m["name"] for m in ps_data.get("models", [])]
        print("Currently loaded models:", models)
        for m in models:
            req = urllib.request.Request(
                "http://127.0.0.1:11434/api/generate",
                data=json.dumps({"model": m, "keep_alive": 0}).encode(),
                headers={"Content-Type": "application/json"}
            )
            urllib.request.urlopen(req)
            print(f"Unloaded {m}")
except Exception as e:
    print(f"Error checking/unloading: {e}")
