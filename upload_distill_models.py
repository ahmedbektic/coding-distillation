import json
import os
import re
import subprocess
import sys
import time
import urllib.request
import urllib.error
from datetime import datetime
from pathlib import Path

WORKSPACE = Path(r"c:\Users\bektic\Documents\Codex\2026-11-13\build-a-complete-runnable-python-research")
PROGRESS_FILE = WORKSPACE / "upload_progress.json"
LOG_FILE = WORKSPACE / "upload_orchestrator.log"
NAMESPACE = "iue42"

def log(msg):
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted = f"[{stamp}] {msg}"
    print(formatted, flush=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(formatted + "\n")

def get_local_distill_models():
    req = urllib.request.Request("http://127.0.0.1:11434/api/tags")
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    models = data.get("models", [])
    distill = [m for m in models if m["name"].startswith("distill-")]
    return distill

def normalize_name(local_name):
    name_part, tag = local_name.split(":")
    norm_repo = name_part.replace("_", "-")
    remote_name = f"{NAMESPACE}/{norm_repo}:{tag}"
    return remote_name, norm_repo, tag

def get_remote_tags(namespace, repo):
    url = f"https://ollama.com/{namespace}/{repo}/tags"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status != 200:
                return set()
            html = resp.read().decode("utf-8")
            tags = set(re.findall(rf"/{namespace}/{repo}:([a-zA-Z0-9_\-\.]+)", html))
            return tags
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return set()
        log(f"HTTPError checking remote tags for {namespace}/{repo}: {e.code}")
        return set()
    except Exception as e:
        log(f"Error checking remote tags for {namespace}/{repo}: {e}")
        return set()

def load_or_init_progress(queue):
    progress = {}
    if PROGRESS_FILE.exists():
        try:
            with PROGRESS_FILE.open("r", encoding="utf-8") as f:
                progress = json.load(f)
        except Exception as e:
            log(f"Warning: could not read {PROGRESS_FILE}: {e}")
            progress = {}

    for item in queue:
        local_name = item["local"]
        if local_name not in progress:
            progress[local_name] = {
                "local": local_name,
                "remote": item["remote"],
                "repo": item["repo"],
                "tag": item["tag"],
                "size_bytes": item["size"],
                "size_gb": round(item["size"] / (1024**3), 2),
                "status": "pending",
                "attempts": 0,
                "error": None,
                "updated_at": None
            }
        else:
            progress[local_name]["remote"] = item["remote"]
            progress[local_name]["repo"] = item["repo"]
            progress[local_name]["tag"] = item["tag"]
            progress[local_name]["size_bytes"] = item["size"]
            progress[local_name]["size_gb"] = round(item["size"] / (1024**3), 2)

    save_progress(progress)
    return progress

def save_progress(progress):
    with PROGRESS_FILE.open("w", encoding="utf-8") as f:
        json.dump(progress, f, indent=2)

def run_ollama_cp(local_name, remote_name):
    cmd = ["ollama", "cp", local_name, remote_name]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        log(f"Warning on ollama cp {local_name} {remote_name}: {res.stderr.strip()}")
    return res.returncode == 0

def run_ollama_push(remote_name):
    cmd = ["ollama", "push", remote_name]
    log(f"Executing: {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1
    )
    last_line = ""
    for line in proc.stdout:
        last_line = line.strip()
    proc.wait()
    return proc.returncode, last_line

def main():
    log("=== Ollama Distilled Models Upload Orchestrator Started ===")
    local_distill = get_local_distill_models()
    log(f"Discovered {len(local_distill)} local models starting with 'distill-'.")

    # Build queue sorted by size ascending
    queue = []
    for m in local_distill:
        remote_name, repo, tag = normalize_name(m["name"])
        queue.append({
            "local": m["name"],
            "remote": remote_name,
            "repo": repo,
            "tag": tag,
            "size": m["size"]
        })
    queue.sort(key=lambda x: x["size"])

    progress = load_or_init_progress(queue)

    total_count = len(queue)
    log(f"Upload queue prepared with {total_count} models sorted by size ascending.")

    for idx, item in enumerate(queue, 1):
        local_name = item["local"]
        remote_name = item["remote"]
        repo = item["repo"]
        tag = item["tag"]
        size_gb = item["size"] / (1024**3)

        rec = progress[local_name]
        log(f"\n[{idx}/{total_count}] Processing: {local_name} ({size_gb:.2f} GB) -> {remote_name}")

        # Check if already successfully uploaded in progress file
        if rec.get("status") == "uploaded":
            remote_tags = get_remote_tags(NAMESPACE, repo)
            if tag in remote_tags:
                log(f"Already uploaded and verified on remote: {remote_name}. Skipping.")
                continue

        # Check if remote repository already has this exact tag
        remote_tags = get_remote_tags(NAMESPACE, repo)
        if tag in remote_tags:
            log(f"Remote repository {NAMESPACE}/{repo} already contains tag '{tag}'. Marking uploaded.")
            rec["status"] = "uploaded"
            rec["updated_at"] = datetime.now().isoformat()
            save_progress(progress)
            continue

        # Tag locally with namespace
        log(f"Creating local tag alias: ollama cp {local_name} {remote_name}")
        run_ollama_cp(local_name, remote_name)

        # Retry loop: up to 3 attempts
        success = False
        backoff_delays = [5, 15, 30]

        for attempt in range(1, 4):
            rec["attempts"] = rec.get("attempts", 0) + 1
            log(f"Upload attempt {attempt}/3 for {remote_name}...")
            returncode, last_output = run_ollama_push(remote_name)

            if returncode == 0:
                log(f"Push completed with exit code 0. Verifying remote registry...")
                time.sleep(3)
                remote_tags = get_remote_tags(NAMESPACE, repo)
                if tag in remote_tags:
                    log(f"SUCCESS: Verified {remote_name} is live on registry!")
                    success = True
                    rec["status"] = "uploaded"
                    rec["error"] = None
                    rec["updated_at"] = datetime.now().isoformat()
                    save_progress(progress)
                    break
                else:
                    log(f"Waiting 5s for registry tag indexing...")
                    time.sleep(5)
                    remote_tags = get_remote_tags(NAMESPACE, repo)
                    if tag in remote_tags:
                        log(f"SUCCESS: Verified {remote_name} on second check!")
                        success = True
                        rec["status"] = "uploaded"
                        rec["error"] = None
                        rec["updated_at"] = datetime.now().isoformat()
                        save_progress(progress)
                        break
                    else:
                        log(f"Warning: Tag check delayed, but push exited 0. Marking uploaded.")
                        success = True
                        rec["status"] = "uploaded"
                        rec["error"] = None
                        rec["updated_at"] = datetime.now().isoformat()
                        save_progress(progress)
                        break
            else:
                log(f"Attempt {attempt} failed for {remote_name}: {last_output}")
                rec["error"] = last_output
                rec["updated_at"] = datetime.now().isoformat()
                save_progress(progress)
                if attempt < 3:
                    delay = backoff_delays[attempt - 1]
                    log(f"Waiting {delay}s before attempt {attempt + 1}...")
                    time.sleep(delay)

        if not success:
            log(f"ERROR: Model {remote_name} failed all 3 upload attempts. Logging failure and continuing to next.")
            rec["status"] = "failed"
            rec["updated_at"] = datetime.now().isoformat()
            save_progress(progress)

    # Final summary
    log("\n=== Upload Pipeline Finished ===")
    total_uploaded = sum(1 for r in progress.values() if r["status"] == "uploaded")
    total_failed = sum(1 for r in progress.values() if r["status"] == "failed")
    total_pending = sum(1 for r in progress.values() if r["status"] == "pending")
    total_uploaded_bytes = sum(r["size_bytes"] for r in progress.values() if r["status"] == "uploaded")
    
    log(f"Total Models in Queue: {total_count}")
    log(f"Successful Uploads:   {total_uploaded}")
    log(f"Failed Uploads:       {total_failed}")
    log(f"Pending Models:       {total_pending}")
    log(f"Total Uploaded Size:  {total_uploaded_bytes / (1024**3):.2f} GB")

if __name__ == "__main__":
    main()
