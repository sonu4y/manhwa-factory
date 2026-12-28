"""The one command: story file in, finished video out.

  python make_video.py stories/ep01.txt              full video
  python make_video.py stories/ep01.txt --draft      same, with plain coloured cards instead of drawings
  python make_video.py --idea "a betrayed chef..."   write a new story first (needs GEMINI_API_KEY)
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

from bot import animate, art, render, story as story_mod

ROOT = Path(__file__).resolve().parent
VOICE_FILES = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"


def voice_models(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, src in (("kokoro.onnx", "kokoro-v1.0.onnx"), ("voices.bin", "voices-v1.0.bin")):
        if not (folder / name).exists():
            print("downloading voice file", src)
            tmp = folder / (name + ".part")
            urllib.request.urlretrieve(VOICE_FILES + src, tmp)
            tmp.rename(folder / name)
    return folder


def draft_cards(story, folder):
    from PIL import Image, ImageDraw, ImageFont
    out = []
    for i, p in enumerate(story.panels):
        im = Image.new("RGB", (1344, 768), f"hsl({i * 47 % 360},35%,32%)")
        ImageDraw.Draw(im).text((672, 330), f"{i}  {', '.join(p.cast)}\n{p.desc}"[:120], anchor="mm",
                                font=ImageFont.truetype(str(render.FONT), 26), fill="white", align="center")
        path = folder / f"draft_{i:03d}.jpg"
        im.save(path)
        out.append(path)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("story", nargs="?")
    ap.add_argument("--idea")
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--still", action="store_true", help="skip the animating (it takes about 4 minutes a shot without a graphics card)")
    ap.add_argument("--start", type=float, default=0, help="second to start from (for previews)")
    ap.add_argument("--seconds", type=float, help="length of a preview")
    ap.add_argument("--work", type=Path, default=ROOT / "work", help="cache folder for voices and drawings")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    cfg = json.loads((ROOT / "config.json").read_text())
    if a.idea:
        from bot import writer
        a.story = writer.write(a.idea, cfg, ROOT / "stories")
    if not a.story:
        ap.error("give a story file or --idea")
    src = Path(a.story)
    story = story_mod.parse(src.read_text(encoding="utf-8"))
    print(f"{story.title}: {len(story.chapters)} chapters, {len(story.panels)} panels, {story.words} words")
    cache = a.work / "voice"
    cache.mkdir(parents=True, exist_ok=True)
    models = voice_models(a.work / "models")
    pics = a.work / "art" / src.stem
    pics.mkdir(parents=True, exist_ok=True)
    paths = draft_cards(story, pics) if a.draft else art.draw(story, cfg, pics)
    clips = None
    if not (a.draft or a.still):
        clips = a.work / "clips" / src.stem
        animate.animate(story, paths, clips, a.work / "animate")
    out = a.out or ROOT / "videos" / f"{src.stem}{'_draft' if a.draft else ''}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    total, _ = render.render(story, paths, cfg, cache, models, out, a.start, a.seconds, clips=clips)
    if not a.seconds and not cfg["min_minutes"] <= total / 60 <= cfg["max_minutes"]:
        print(f"NOTE: the video is {total / 60:.1f} min, outside the {cfg['min_minutes']}-{cfg['max_minutes']} min target")
    print("done:", out)


if __name__ == "__main__":
    sys.exit(main())
