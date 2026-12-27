"""The scheduled run, in three steps. GitHub Actions calls them one after another (see .github/workflows).

  python auto.py story [--idea "..."]     write a new story into build/
  python auto.py draw --part 1 --of 4     draw a share of the pictures
  python auto.py video [--privacy ...]    narrate, edit, and upload when YT_TOKEN_JSON is set
"""
import argparse
import datetime
import json
import os
import shutil
import sys
from pathlib import Path

from bot import story as story_mod

ROOT = Path(__file__).resolve().parent
BUILD, PICS = ROOT / "build", ROOT / "build" / "pictures"
STORY, META = BUILD / "story.txt", BUILD / "meta.json"
HISTORY, IDEAS = ROOT / "history.json", ROOT / "ideas.txt"


def load():
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    return cfg, story_mod.parse(STORY.read_text(encoding="utf-8"))


def history():
    return json.loads(HISTORY.read_text(encoding="utf-8")) if HISTORY.exists() else []


def next_idea(past):
    """The first idea in ideas.txt that has not been used yet, or a new one from Gemini."""
    used = {h["idea"] for h in past}
    if IDEAS.exists():
        for line in IDEAS.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#") and line.strip() not in used:
                return line.strip()
    from bot import writer
    return writer.new_idea([f"{h['title']}: {h['idea']}" for h in past])


def write_story(a):
    from bot import writer
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    idea = a.idea or next_idea(history())
    print("idea:", idea)
    BUILD.mkdir(exist_ok=True)
    shutil.move(writer.write(idea, cfg, BUILD), STORY)
    _, story = load()
    print(f"{story.title}: {len(story.chapters)} chapters, {len(story.panels)} panels, {story.words} words")
    META.write_text(json.dumps({"idea": idea, **writer.blurb(story)}, ensure_ascii=False, indent=1), encoding="utf-8")


def draw(a):
    from bot import art
    cfg, story = load()
    art.draw(story, cfg, PICS, only=set(range(a.part - 1, len(story.panels), a.of)))


def video(a):
    from bot import art, render, youtube
    from make_video import voice_models
    cfg, story = load()
    meta = json.loads(META.read_text(encoding="utf-8"))
    out = BUILD / "video.mp4"
    if not out.exists():
        paths = art.draw(story, cfg, PICS)                     # draws only what a drawing step missed
        cache = BUILD / "voice"
        cache.mkdir(exist_ok=True)
        total, _ = render.render(story, paths, cfg, cache, voice_models(ROOT / "work" / "models"), out)
        if not cfg["min_minutes"] <= total / 60 <= cfg["max_minutes"]:
            sys.exit(f"The video is {total / 60:.1f} minutes long, so it was not uploaded.")
    sign_in = os.environ.get("YT_TOKEN_JSON", "").strip()
    if not sign_in:
        print("YT_TOKEN_JSON is not set, so the video was made but not uploaded.")
        return
    text = f"{meta['description']}\n\nChapters\n{out.with_suffix('.chapters.txt').read_text(encoding='utf-8')}\n" \
           + " ".join("#" + t.replace(" ", "") for t in meta["tags"][:3])
    vid = youtube.upload(out, story.title, text, meta["tags"], a.privacy or cfg["privacy"], sign_in)
    print(f"uploaded: https://youtu.be/{vid}")
    name = f"{datetime.date.today()}_{vid}.txt"
    shutil.copy(STORY, ROOT / "stories" / name)
    HISTORY.write_text(json.dumps(history() + [{
        "date": str(datetime.date.today()), "title": story.title, "idea": meta["idea"], "video": vid, "story": name}],
        ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    s = sub.add_parser("story")
    s.add_argument("--idea", default="")
    s = sub.add_parser("draw")
    s.add_argument("--part", type=int, default=1)
    s.add_argument("--of", type=int, default=1)
    s = sub.add_parser("video")
    s.add_argument("--privacy", default="", choices=["", "public", "unlisted", "private"])
    a = ap.parse_args()
    {"story": write_story, "draw": draw, "video": video}[a.step](a)


if __name__ == "__main__":
    main()
