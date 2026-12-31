"""Animates shots on a rented RunPod graphics card.

  python cloud/runpod.py stories/ep03.txt --pictures work/fine --out work/clips --only 000a,001a --max-minutes 45

Rents a machine, sends the pictures, saves every finished shot at once, and always deletes the machine at the end.
Shots already in --out are skipped. RUNPOD_API_KEY is read from the environment; leave it out where the network adds the key itself.
"""
import argparse
import json
import os
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
API = "https://api.runpod.io/v2"
IMAGE = "runpod/pytorch:1.2.0-cu1281-torch290-ubuntu2404"
REPO = "https://github.com/sonu4y/manhwa-factory"
SETUP = """set -e
command -v ffmpeg >/dev/null || (apt-get update -q && apt-get install -yq ffmpeg)
git clone -q {repo} /workspace/bot && cd /workspace/bot && git checkout -q {commit}
grep -v '^torch=' requirements.txt > /tmp/needs.txt
python -m pip install -q --break-system-packages -r /tmp/needs.txt
exec python -u cloud/worker.py"""
# if the setup breaks, nobody is there to delete the machine, so a second clock runs beside it
GUARD = "(sleep {seconds}; curl -s -X DELETE -H \"Authorization: Bearer $RUNPOD_API_KEY\" https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID) &\n"


def call(url, method="GET", body=None, headers=None, tries=4, timeout=90):
    for n in range(tries):
        try:
            ask = urllib.request.Request(url, data=body, method=method, headers={"User-Agent": "manhwa-bot", **(headers or {})})
            with urllib.request.urlopen(ask, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 502, 503, 504, 524) or n == tries - 1:
                raise RuntimeError(f"{method} {url.split('?')[0]}: {e.code} {e.read()[:500]}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if n == tries - 1:
                raise
        time.sleep(3 * 2 ** n)


def api(path, method="GET", body=None, tries=4):
    key = os.environ.get("RUNPOD_API_KEY")
    head = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
    out = call(API + path, method, json.dumps(body).encode() if body is not None else None, head, tries)
    return json.loads(out) if out else None


def rent(gpu, minutes, token):
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    script = GUARD.format(seconds=int(minutes * 60 + 120)) + SETUP.format(repo=REPO, commit=commit)
    # one try only: a repeated request could rent two machines
    return api("/pods", "POST", {
        "name": "manhwa-bot", "image": IMAGE, "gpu": {"id": gpu, "count": 1, "minRamPerGpu": 30}, "cloud": "SECURE", "disk": 90,
        "ports": ["8000/http"], "entrypoint": ["bash", "-c"], "cmd": [script],
        "env": {"WORKER_TOKEN": token, "MAX_MINUTES": str(minutes), "HF_HUB_DISABLE_PROGRESS_BARS": "1"}}, tries=1)


def delete(pod):
    for n in range(6):
        try:
            api(f"/pods/{pod}", "DELETE")
        except RuntimeError as e:
            if " 404 " not in str(e):
                print("delete failed, trying again:", e)
        if pod not in [p["id"] for p in api("/pods")["pods"]]:
            return print("machine deleted")
        time.sleep(5)
    print(f"THE MACHINE {pod} IS STILL THERE. Delete it on the RunPod website, it uses credit.")


def run(base, token, a, pictures, need, only, ready):
    head, end, told, out = {"X-Worker-Token": token}, time.time() + a.max_minutes * 60, 0, a.out
    while True:                                                # the machine needs a few minutes to install everything
        try:
            json.loads(call(base + "/status", headers=head, tries=1, timeout=20))
            break
        except (RuntimeError, OSError, ValueError):
            if time.time() > end:
                raise RuntimeError("the machine did not start in time") from None
            time.sleep(10)
    print("machine is ready, sending pictures")
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda p: call(f"{base}/in/{p.name}", "PUT", p.read_bytes(), head), need))
    for p in ready:
        call(f"{base}/in/{p.name}", "PUT", p.read_bytes(), head)
    call(base + "/in/story.txt", "PUT", a.story.read_bytes(), head)
    again = json.loads(a.again.read_text()) if a.again else None
    job = {"pictures": [p.name for p in pictures], "only": only, "again": again, "seed": a.seed}
    call(base + "/in/job.json", "PUT", json.dumps(job).encode(), head)
    out.mkdir(parents=True, exist_ok=True)
    while time.time() < end:
        s = json.loads(call(base + "/status", headers=head))
        for line in s["log"][told:]:
            print("  ", line, flush=True)
        told = len(s["log"])
        for name in s["done"]:
            if not (out / name).exists():
                tmp = out / (name + ".part")
                tmp.write_bytes(call(f"{base}/out/{name}", headers=head))
                tmp.rename(out / name)
        if s["error"]:
            raise RuntimeError(s["error"])
        if s["stage"] == "done":
            return
        time.sleep(5)
    raise RuntimeError("out of time; finished shots are saved, run again for the rest")


def main():
    from bot import animate, art, story as story_mod
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("story", type=Path)
    ap.add_argument("--pictures", type=Path, required=True, help="folder with the finished (fine) pictures")
    ap.add_argument("--config", type=Path, default=ROOT / "config.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", help="shots to make, such as 000a,000b")
    ap.add_argument("--again", type=Path, help="json file with retry numbers")
    ap.add_argument("--ready", type=Path, help="folder with prepared first frames, named the way bot/animate.py names them")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gpu", default="NVIDIA GeForce RTX 4090")
    ap.add_argument("--max-minutes", type=float, default=45, help="the machine is deleted after this, finished or not")
    a = ap.parse_args()
    s = story_mod.parse(a.story.read_text(encoding="utf-8"))
    cfg = json.loads(a.config.read_text())                     # redrawn pictures leave old ones behind, so go by the exact name
    pictures = [a.pictures / art.fine_path(art.path_for(i, p, s, cfg, Path("."))[0], p, s, cfg).name for i, p in enumerate(s.panels)]
    missing = [p.name for p in pictures if not p.exists()]
    if missing:
        sys.exit(f"{len(missing)} pictures are missing, such as {missing[0]}")
    want = set(a.only.split(",")) if a.only else None
    jobs = [j for j in animate.jobs_for(s, pictures, a.out) if not j[4].exists() and (want is None or j[0] in want)]
    if not jobs:
        return print("nothing to animate")
    need = {j[2] for j in jobs}
    ready = [f for f in (a.ready / f"{j[0]}_{j[4].stem[4:]}.pt" for j in jobs) if f.exists()] if a.ready else []
    print(f"{len(ready)} shots have a prepared first frame")
    before = api("/billing/balance")
    print(f"{len(jobs)} shots, balance before: {before}")
    token, pod, began = secrets.token_urlsafe(32), None, time.time()
    try:
        pod = rent(a.gpu, a.max_minutes, token)["id"]
        print("rented", pod, flush=True)
        base = f"https://{pod}-8000.proxy.runpod.net"
        run(base, token, a, pictures, need, [j[0] for j in jobs], ready)
    finally:
        if pod:
            delete(pod)
        print(f"rented for {(time.time() - began) / 60:.1f} minutes, balance after: {api('/billing/balance')}")


if __name__ == "__main__":
    main()
