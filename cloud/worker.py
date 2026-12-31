"""Runs on the rented machine: takes pictures in, animates them, hands the shots back, then deletes the machine.

Started by cloud/runpod.py. Every request needs the one-time password in the WORKER_TOKEN variable.
  PUT /in/<name>    one picture, story.txt, a prepared first frame (.pt), or job.json (which starts the work)
  GET /status       what is ready, how long each shot took, and any error
  GET /out/<name>   one finished shot
The machine deletes itself after MAX_MINUTES, or after IDLE_MINUTES without a request, so a lost connection can't eat the credit.
"""
import hmac
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
BOX = Path(os.environ.get("WORKER_DIR", "/workspace/box"))
TOKEN = os.environ["WORKER_TOKEN"]
MAX_MINUTES = float(os.environ.get("MAX_MINUTES", 60))
IDLE_MINUTES = float(os.environ.get("IDLE_MINUTES", 15))
START = time.time()
NAME = re.compile(r"[\w-]+\.(jpg|json|txt|mp4|pt)")                   # no folders, so nothing outside the box can be reached
state = {"stage": "waiting", "log": [], "error": None}
seen = [time.time()]
started = threading.Lock()


def log(*words):
    line = " ".join(map(str, words))
    state["log"].append(f"{time.time() - START:.0f}s {line}")
    print(line, flush=True)


def work():
    try:
        from bot import animate, story
        job = json.loads((BOX / "in" / "job.json").read_text())
        s = story.parse((BOX / "in" / "story.txt").read_text(encoding="utf-8"))
        state["stage"] = "animating"
        log("device", animate.device())
        animate.animate(s, [BOX / "in" / n for n in job["pictures"]], BOX / "out", BOX / "animate", seed=job.get("seed", 1),
                        only=set(job["only"]) if job.get("only") else None, again=job.get("again"), log=log)
        state["stage"] = "done"
    except Exception:
        state.update(stage="failed", error=traceback.format_exc()[-3000:])
        log("failed")


def delete_machine():
    """RunPod gives every machine a key that works only for that machine."""
    pod, key = os.environ.get("RUNPOD_POD_ID"), os.environ.get("RUNPOD_API_KEY")
    print("deleting this machine", flush=True)
    if pod:
        ask = urllib.request.Request(f"https://rest.runpod.io/v1/pods/{pod}", method="DELETE",
                                     headers={"Authorization": f"Bearer {key}", "User-Agent": "manhwa-bot"})
        try:
            urllib.request.urlopen(ask, timeout=30)
        except Exception as e:
            print("could not delete by web:", e, flush=True)
        for command in (["runpodctl", "pod", "delete", pod], ["runpodctl", "remove", "pod", pod], ["runpodctl", "pod", "stop", pod]):
            if shutil.which(command[0]) and subprocess.run(command).returncode == 0:
                return
    else:
        os._exit(1)


def watch():
    while True:
        time.sleep(10)
        if time.time() - START > MAX_MINUTES * 60 or time.time() - seen[0] > IDLE_MINUTES * 60:
            delete_machine()


class Handler(BaseHTTPRequestHandler):
    def _ok(self):
        if hmac.compare_digest(self.headers.get("X-Worker-Token", ""), TOKEN):
            seen[0] = time.time()
            return True
        self._send(403, b"no")
        return False

    def _send(self, code, body, kind="application/octet-stream"):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self._ok():
            return
        name = self.path.rsplit("/", 1)[-1]
        if self.path == "/status":
            done = sorted(f.name for f in (BOX / "out").glob("*.mp4") if not f.name.endswith(".part.mp4"))
            self._send(200, json.dumps({**state, "log": state["log"][-1500:], "done": done, "alive": time.time() - START}).encode(), "application/json")
        elif self.path.startswith("/out/") and NAME.fullmatch(name) and (BOX / "out" / name).exists():
            self._send(200, (BOX / "out" / name).read_bytes())
        else:
            self._send(404, b"")

    def do_PUT(self):
        if not self._ok():
            return
        name = self.path.rsplit("/", 1)[-1]
        size = int(self.headers.get("Content-Length", 0))
        if not (self.path.startswith("/in/") and NAME.fullmatch(name) and 0 < size < 50_000_000):
            return self._send(400, b"")
        body = self.rfile.read(size)
        if len(body) != size:
            return self._send(400, b"")
        (BOX / ("animate" if name.endswith(".pt") else "in") / name).write_bytes(body)   # animate.py looks for prepared files there
        if name == "job.json" and started.acquire(blocking=False):   # one job for each machine
            state["stage"] = "loading"
            threading.Thread(target=work, daemon=True).start()
        self._send(200, b"ok")

    def log_message(self, *_):
        pass


if __name__ == "__main__":
    for d in ("in", "out", "animate"):
        (BOX / d).mkdir(parents=True, exist_ok=True)
    threading.Thread(target=watch, daemon=True).start()
    ThreadingHTTPServer(("0.0.0.0", int(os.environ.get("PORT", 8000))), Handler).serve_forever()
