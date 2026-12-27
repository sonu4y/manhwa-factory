"""Signs in to YouTube once, on your own computer, so that the bot can upload to your channel.

  1. Put client_secret.json (Google Cloud > Credentials > OAuth client, type "Desktop app") next to this file.
  2. Run:  py get_youtube_sign_in.py
  3. Pick the Google account and the channel to post to, and press Allow.

It writes youtube_sign_in.json. The whole text of that file goes into the GitHub secret YT_TOKEN_JSON.
Never share the file and never add it to the repository.
"""
import json
import secrets
import sys
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCOPES = "https://www.googleapis.com/auth/youtube.upload https://www.googleapis.com/auth/youtube.readonly"


def main():
    source = HERE / "client_secret.json"
    if not source.exists():
        sys.exit(f"Put client_secret.json in this folder first: {HERE}")
    client = json.loads(source.read_text(encoding="utf-8-sig")).get("installed")
    if not client:
        sys.exit("This client_secret.json is for another app type. Create an OAuth client of type 'Desktop app'.")
    state, answer = secrets.token_urlsafe(16), {}

    class Reply(BaseHTTPRequestHandler):
        def do_GET(self):
            got = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(self.path).query))
            if got.get("state") == state:
                answer.update(got)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"Done. You can close this tab and go back to the other window.")

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Reply)
    back = f"http://127.0.0.1:{server.server_port}"
    url = "https://accounts.google.com/o/oauth2/v2/auth?" + urllib.parse.urlencode({
        "client_id": client["client_id"], "redirect_uri": back, "response_type": "code", "scope": SCOPES,
        "access_type": "offline", "prompt": "consent select_account", "state": state})
    print("Opening your browser. If nothing opens, copy this address into it:\n" + url)
    webbrowser.open(url)
    while not answer:
        server.handle_request()
    if "code" not in answer:
        sys.exit("Sign-in was not finished: " + answer.get("error", "no answer"))
    data = urllib.parse.urlencode({
        "client_id": client["client_id"], "client_secret": client["client_secret"], "code": answer["code"],
        "redirect_uri": back, "grant_type": "authorization_code"}).encode()
    with urllib.request.urlopen("https://oauth2.googleapis.com/token", data, timeout=60) as r:
        token = json.load(r)
    if "youtube.upload" not in token.get("scope", ""):
        sys.exit("The upload permission was not ticked. Run this again and tick every box.")
    ask = urllib.request.Request("https://www.googleapis.com/youtube/v3/channels?part=snippet&mine=true",
                                 headers={"Authorization": "Bearer " + token["access_token"]})
    try:
        with urllib.request.urlopen(ask, timeout=60) as r:
            found = json.load(r).get("items", [])
    except urllib.error.HTTPError as ex:
        sys.exit("YouTube did not answer. Is 'YouTube Data API v3' switched on in this Google Cloud project?\n"
                 + ex.read().decode("utf-8", "replace")[:300])
    if not found:
        sys.exit("This account has no YouTube channel. Run this again and pick the right one.")
    out = HERE / "youtube_sign_in.json"
    out.write_text(json.dumps({"client_id": client["client_id"], "client_secret": client["client_secret"],
                               "refresh_token": token["refresh_token"]}), encoding="utf-8")
    print(f"\nThe bot will post to this channel: {found[0]['snippet']['title']}")
    print("Wrong channel? Run this again and pick another one.")
    print(f"Now copy the whole text of {out.name} into the GitHub secret YT_TOKEN_JSON.")


if __name__ == "__main__":
    main()
