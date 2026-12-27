"""Uploads a finished video with the YouTube Data API. Uses only the Python standard library."""
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = os.environ.get("YT_API", "https://www.googleapis.com")
TOKEN_URL = os.environ.get("YT_TOKEN_URL", "https://oauth2.googleapis.com/token")
CHUNK = 16 * 1024 * 1024                                       # must be a multiple of 256 KB
AGAIN = "Run get_youtube_sign_in.py on your computer again and replace the YT_TOKEN_JSON secret."


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a):                            # 308 means "keep sending" here, not a redirect
        return None


_open = urllib.request.build_opener(_NoRedirect).open


def access_token(sign_in):
    try:
        saved = json.loads(sign_in)
        form = {k: saved[k] for k in ("client_id", "client_secret", "refresh_token")}
    except (ValueError, KeyError, TypeError):
        raise SystemExit("YT_TOKEN_JSON is not the text that get_youtube_sign_in.py printed. " + AGAIN)
    data = urllib.parse.urlencode({**form, "grant_type": "refresh_token"}).encode()
    try:
        with urllib.request.urlopen(TOKEN_URL, data, timeout=60) as r:
            return json.load(r)["access_token"]
    except urllib.error.HTTPError as ex:
        text = ex.read().decode("utf-8", "replace")
        if "invalid_grant" in text:
            raise SystemExit("The YouTube sign-in has expired or was removed. " + AGAIN)
        raise SystemExit(f"Google refused the YouTube sign-in: {text[:300]}")


def upload(path, title, description, tags, privacy, sign_in, log=print):
    """Sends the file in pieces, picking up where it stopped after a network problem. Returns the video id."""
    path = Path(path)
    size = path.stat().st_size
    token = access_token(sign_in)
    body = json.dumps({
        "snippet": {"title": title[:100], "description": description[:4900], "tags": tags[:20], "categoryId": "24"},
        "status": {"privacyStatus": privacy, "selfDeclaredMadeForKids": False}}).encode()
    start = urllib.request.Request(
        f"{API}/upload/youtube/v3/videos?uploadType=resumable&part=snippet,status", body,
        {"Authorization": "Bearer " + token, "Content-Type": "application/json; charset=UTF-8",
         "X-Upload-Content-Length": str(size), "X-Upload-Content-Type": "video/mp4"})
    try:
        with _open(start, timeout=60) as r:
            session = r.headers["Location"]
    except urllib.error.HTTPError as ex:
        raise SystemExit(f"YouTube refused the upload: {ex.read().decode('utf-8', 'replace')[:500]}")
    done, tries = 0, 0
    with path.open("rb") as f:
        while True:
            f.seek(done)
            piece = f.read(CHUNK) if tries == 0 else b""       # after a problem, first ask how much arrived
            span = f"bytes {done}-{done + len(piece) - 1}/{size}" if piece else f"bytes */{size}"
            req = urllib.request.Request(session, piece, {"Content-Range": span}, method="PUT")
            try:
                with _open(req, timeout=600) as r:
                    return json.load(r)["id"]
            except urllib.error.HTTPError as ex:
                if ex.code == 308:
                    got = ex.headers.get("Range")
                    done, tries = int(got.rsplit("-", 1)[1]) + 1 if got else 0, 0
                    log(f"  uploaded {done * 100 // size}%")
                    continue
                if ex.code < 500:
                    raise SystemExit(f"YouTube stopped the upload: {ex.read().decode('utf-8', 'replace')[:500]}")
                problem = f"HTTP {ex.code}"
            except OSError as ex:
                problem = repr(ex)
            tries += 1
            if tries > 7:
                raise SystemExit("The upload kept failing: " + problem)
            log(f"  {problem}, trying again")
            time.sleep(float(os.environ.get("YT_WAIT", 2 ** tries)))
