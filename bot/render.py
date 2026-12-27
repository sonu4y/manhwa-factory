"""Lays panels, narration, captions, sparkles and music on a timeline and encodes the video.

The look: a new shot every couple of seconds, two or three caption words at a time in a slanted
comic font with a coloured glow, drifting light particles, and a thin coloured frame.
"""
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from . import music
from .voice import RATE, line_audio

W, H = 1920, 1080
CAP_Y, CAP_H = 900, 160
ASSETS = Path(__file__).parent.parent / "assets"
FONT = ASSETS / "Bangers-Regular.ttf"
UI_FONT = ASSETS / "Inter-Bold.otf"


# ---------------------------------------------------------------- timeline

def caption_chunks(text, limit=20):
    """Two to four words at a time, never running across the end of a phrase."""
    out = []
    for phrase in re.findall(r"[^,.!?]+[,.!?]*[\"']?", text):
        words, cur = phrase.split(), ""
        for w in words:
            if cur and len(cur) + 1 + len(w) > limit:
                out.append(cur)
                cur = w
            else:
                cur = (cur + " " + w).strip()
        if cur:
            if out and len(cur) <= 4 and words[:1] != [cur] and len(out[-1]) < limit + 4:
                out[-1] += " " + cur
            else:
                out.append(cur)
    return out


def _weight(chunk):
    """Roughly how long a chunk takes to say; punctuation adds a pause."""
    n = len(re.sub(r"[^A-Za-z0-9]", "", chunk)) + 1.2 * len(chunk.split())
    if re.search(r"[.!?][\"']?$", chunk):
        n += 7
    elif re.search(r",[\"']?$", chunk):
        n += 3.5
    return n


def _voiced_map(a):
    """Time against amount of speech so far, so that captions wait during real pauses."""
    hop = RATE // 100
    n = len(a) // hop
    e = np.sqrt((a[:n * hop].reshape(n, hop) ** 2).mean(1))
    on = np.convolve((e > 0.012).astype(float), np.ones(9), "same") > 0
    return np.concatenate([[0], np.cumsum(np.where(on, 1.0, 0.45))])


def build_timeline(story, cfg, cache, models, log=print):
    """Returns (shots, captions, voice track, music track, total seconds, chapter starts)."""
    shots, caps, chunks, beds, marks = [], [], [], [], []
    t, idx, done = 0.0, 0, 0
    total = sum(len(p.lines) for p in story.panels)
    cut_len = cfg["cut_seconds"]
    for ch in story.chapters:
        ch_start = t
        marks.append((t, ch.title))
        for pi, p in enumerate(ch.panels):
            p_start, starts = t, []
            for line in p.lines:
                a = line_audio(line, story, cfg, cache, models)
                parts = caption_chunks(line.text)
                w = np.cumsum([0] + [_weight(x) for x in parts])
                voiced = _voiced_map(a)
                at = np.interp(w / w[-1] * voiced[-1], voiced, np.arange(len(voiced)) / 100)
                for k, part in enumerate(parts):
                    caps.append((t + at[k], t + at[k + 1], part))
                    starts.append(t + at[k])
                gap = cfg["chapter_gap"] if pi == len(ch.panels) - 1 else cfg["gap"]
                pad = np.zeros(int(gap * RATE), np.float32)
                chunks += [a, pad]
                t += (len(a) + len(pad)) / RATE
                done += 1
                if done % 50 == 0:
                    log(f"  narration {done}/{total}, {t / 60:.1f} min")
            # cut to a new framing every couple of seconds, on a caption change
            cuts = [p_start]
            for s in starts:
                if s - cuts[-1] >= cut_len and t - s >= cut_len * 0.6:
                    cuts.append(s)
            for j, s in enumerate(cuts):
                shots.append(dict(start=s, panel=idx, move=j, people=len(p.cast)))
            idx += 1
        beds.append((ch_start, t - ch_start, ch.mood))
    for a, b in zip(shots, shots[1:]):
        a["end"] = b["start"]
    shots[-1]["end"] = t
    voice = np.concatenate(chunks)
    bed = np.zeros(len(voice) + RATE, np.float32)
    for i, (s, d, mood) in enumerate(beds):
        m = music.make(mood, d, seed=i + cfg.get("seed", 1))
        k = int(s * RATE)
        bed[k:k + len(m)] += m[:len(bed) - k]
    return shots, caps, voice, bed[:len(voice)], t, marks


# ---------------------------------------------------------------- camera

_cascade = None


def find_faces(img, people=2):
    """Anime faces as (cx, cy, size) from 0 to 1, left to right."""
    global _cascade
    if _cascade is None:
        _cascade = cv2.CascadeClassifier(str(ASSETS / "lbpcascade_animeface.xml"))
    h, w = img.shape[:2]
    small = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (960, 960 * h // w))
    found = _cascade.detectMultiScale(cv2.equalizeHist(small), 1.08, 5, minSize=(50, 50))
    sh = small.shape[0]
    faces = [(float(x + s / 2) / 960, float(y + s / 2) / sh, float(s) / sh) for x, y, s, _ in found]
    keep = []
    for f in sorted(faces, key=lambda f: -f[2]):               # biggest first; drop stray hits and overlaps
        if len(keep) < people and f[1] < 0.72 and f[2] > 0.45 * faces_max(faces) \
                and all(abs(f[0] - k[0]) > 0.12 for k in keep):
            keep.append(f)
    return sorted(keep)


def faces_max(faces):
    return max(f[2] for f in faces)


def framing(shot, faces):
    """Start and end camera for a shot: ((x, y, zoom), (x, y, zoom))."""
    j, i = shot["move"], shot["panel"]
    flip = 1 if (i + j) % 2 else -1
    if j == 0:                                                 # whole picture first
        d = 0.035 * flip
        return [((.5 - d, .5, 1.09), (.5 + d, .5, 1.09)), ((.5, .5, 1.02), (.5, .5, 1.12)),
                ((.5, .54, 1.10), (.5, .46, 1.10)), ((.5, .5, 1.14), (.5, .5, 1.03))][i % 4]
    if faces:
        x, y, s = faces[(j - 1) % len(faces)]
        close = [1.75, 1.35, 2.0, 1.5][(j - 1) % 4]
        z = float(np.clip(min(close, 0.62 / s), 1.15, 2.1))
        y = y + 0.10 / z
        d = 0.03 * flip / z
        return ((x - d, y, z), (x + d, y, z * 1.05)) if j % 2 else ((x, y + .03, z * 1.06), (x, y - .01, z))
    if shot["people"]:                                         # face not found: stay wide and high
        return (.5 - .04 * flip, .36, 1.22), (.5 + .04 * flip, .34, 1.27)
    spots = [(.36, .42), (.64, .5), (.5, .62), (.5, .38)]
    x, y = spots[(i + j) % 4]
    return (x - .03 * flip, y, 1.45), (x + .03 * flip, y, 1.52)


def camera(img, view, u):
    e = u * 0.65 + (1 - (1 - min(u, 1)) ** 2) * 0.35           # starts quick, then keeps drifting
    cx, cy, z = (a + (b - a) * e for a, b in zip(*view))
    h, w = img.shape[:2]
    s = max(W / w, H / h) * z
    vw, vh = W / s, H / s
    x = np.clip(cx * w - vw / 2, 0, w - vw)
    y = np.clip(cy * h - vh / 2, 0, h - vh)
    m = np.float32([[s, 0, -x * s], [0, s, -y * s]])
    return cv2.warpAffine(img, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def grade(img, cfg):
    """Soft bloom, slightly richer colour: the glossy look."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
    glow = cv2.GaussianBlur(np.where(small > 150, small, small // 3).astype(np.uint8), (0, 0), 7)
    glow = cv2.resize(glow, (w, h), interpolation=cv2.INTER_LINEAR)
    out = 255 - cv2.multiply(255 - img, 255 - cv2.convertScaleAbs(glow, alpha=0.30), scale=1 / 255)
    hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV)
    hsv[..., 1] = cv2.convertScaleAbs(hsv[..., 1], alpha=cfg["color_richness"])
    out = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    warm = cfg["color_warmth"]
    return cv2.multiply(out, (1 + warm, 1 + warm * 0.35, 1 - warm * 0.7, 1.0))


# ---------------------------------------------------------------- overlays

class Sparkles:
    """Drifting embers, soft bokeh and little stars, added as light."""

    def __init__(self, seed=5, count=34):
        rng = np.random.default_rng(seed)
        self.items = []
        for i in range(count):
            kind = ("ember", "star", "bokeh")[0 if i % 7 < 4 else 1 if i % 7 < 6 else 2]
            r = {"ember": rng.integers(4, 11), "star": rng.integers(7, 15), "bokeh": rng.integers(40, 90)}[kind]
            col = np.array([(255, 170, 80), (255, 244, 220), (255, 120, 70)][("ember", "star", "bokeh").index(kind)])
            y, x = np.mgrid[-r * 2:r * 2 + 1, -r * 2:r * 2 + 1] / r
            d = np.hypot(x, y)
            if kind == "star":
                a = np.exp(-d * 3) + np.exp(-np.abs(x) * 14 - np.abs(y) * 1.6) + np.exp(-np.abs(y) * 14 - np.abs(x) * 1.6)
            elif kind == "ember":
                a = np.exp(-(d ** 2) * 2.2)
            else:
                a = 0.26 * np.clip((1.15 - d) * 3, 0, 1)
            sprite = np.clip(a, 0, 1)[..., None] * col
            self.items.append((sprite.astype(np.float32), rng.uniform(0, W), rng.uniform(0, H), rng.uniform(-25, 45),
                               rng.uniform(-60, -15), rng.uniform(0, 6.28), rng.uniform(1.2, 3.0)))

    def draw(self, frame, t):
        for sp, x0, y0, vx, vy, ph, sw in self.items:
            r = sp.shape[0] // 2
            x = int((x0 + vx * t + 25 * np.sin(t * 0.7 + ph)) % (W + 2 * r)) - r
            y = int((y0 + vy * t) % (H + 2 * r)) - r
            x1, y1, x2, y2 = max(0, x - r), max(0, y - r), min(W, x + r + 1), min(H, y + r + 1)
            if x2 <= x1 or y2 <= y1:
                continue
            k = 0.45 + 0.45 * np.sin(t * sw + ph)
            part = cv2.convertScaleAbs(sp[y1 - y + r:y2 - y + r, x1 - x + r:x2 - x + r], alpha=k)
            frame[y1:y2, x1:x2] = cv2.add(frame[y1:y2, x1:x2], part)


def _layer(im):
    a = np.asarray(im, np.uint16)
    al = a[..., 3:4]
    return (a[..., :3] * al // 255).astype(np.uint8), np.repeat(255 - al, 3, 2).astype(np.uint8)


def _put(frame, layer, y=0, x=0):
    rgb, inv = layer
    h, w = rgb.shape[:2]
    part = frame[y:y + h, x:x + w]
    frame[y:y + h, x:x + w] = cv2.add(cv2.multiply(part, inv, scale=1 / 255), rgb)


def caption(text, color):
    text = re.sub(r"[\"“”.,]", "", text).upper().strip()
    font = ImageFont.truetype(str(FONT), 86)
    mask = Image.new("L", (W, CAP_H), 0)
    d = ImageDraw.Draw(mask)
    d.text((W / 2, CAP_H / 2), text, font=font, fill=255, anchor="mm")
    mask = mask.transform(mask.size, Image.AFFINE, (1, 0.16, -0.16 * CAP_H / 2, 0, 1, 0), Image.BICUBIC)
    edge = mask.filter(ImageFilter.MaxFilter(9))
    glow = edge.filter(ImageFilter.GaussianBlur(9)).point(lambda v: min(255, int(v * 1.5)))
    im = Image.new("RGBA", (W, CAP_H), color + "00")
    im.putalpha(ImageChops.lighter(glow, edge))
    im.paste((255, 255, 255, 255), mask=mask)
    return _layer(im)


def frame_overlay(cfg):
    """Thin coloured frame, subscribe badge and (if you add assets/logo.png) a round logo."""
    color = cfg["theme_color"]
    layers = []
    for box in ((0, 0, W, 8), (0, H - 8, W, H), (0, 8, 8, H - 8), (W - 8, 8, W, H - 8)):
        layers.append((_layer(Image.new("RGBA", (box[2] - box[0], box[3] - box[1]), color)), box[1], box[0]))
    if cfg.get("subscribe_badge", True):
        s = 3
        im = Image.new("RGBA", (250 * s, 62 * s), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle([0, 0, 250 * s - 1, 62 * s - 1], 14 * s, fill="white")
        d.rounded_rectangle([7 * s, 7 * s, 243 * s, 55 * s], 10 * s, fill="#ff0000")
        d.text((125 * s, 31 * s), "SUBSCRIBE", font=ImageFont.truetype(str(UI_FONT), 32 * s), fill="white", anchor="mm")
        layers.append((_layer(im.resize((250, 62), Image.LANCZOS)), 24, 24))
    logo = ASSETS / "logo.png"
    if logo.exists():
        n, edge, s = 258, 9, 3                               # flush in the corner, like the reference
        inner = n - 2 * edge
        badge = Image.new("RGBA", (n * s, n * s), (0, 0, 0, 0))
        ImageDraw.Draw(badge).ellipse([0, 0, n * s - 1, n * s - 1], fill=cfg.get("logo_ring_color", color))
        im = Image.open(logo).convert("RGBA").resize((inner * s, inner * s), Image.LANCZOS)
        hole = Image.new("L", im.size, 0)
        ImageDraw.Draw(hole).ellipse([0, 0, inner * s - 1, inner * s - 1], fill=255)
        im.putalpha(ImageChops.multiply(im.getchannel("A"), hole))
        badge.alpha_composite(im, (edge * s, edge * s))
        layers.append((_layer(badge.resize((n, n), Image.LANCZOS)), 0, W - n))
    return layers


class Watermark:
    """Faint channel name that drifts around the picture and turns back at the edges."""

    def __init__(self, cfg):
        text = cfg.get("watermark_text", "")
        self.layer = None
        if not text:
            return
        font = ImageFont.truetype(str(UI_FONT), 46)
        x0, y0, x1, y1 = font.getbbox(text, stroke_width=2)
        im = Image.new("RGBA", (x1 - x0 + 8, y1 - y0 + 8), (0, 0, 0, 0))
        ImageDraw.Draw(im).text((4 - x0, 4 - y0), text, font=font, fill="white", stroke_width=2, stroke_fill="black")
        opacity = cfg.get("watermark_opacity", 0.3)
        im.putalpha(im.getchannel("A").point(lambda a: int(a * opacity)))
        self.layer, self.w, self.h = _layer(im), im.width, im.height

    def draw(self, frame, t):
        if self.layer is None:
            return

        def bounce(distance, low, high):
            d = distance % (2 * (high - low))
            return int(round(low + min(d, 2 * (high - low) - d)))

        _put(frame, self.layer, bounce(420 + 30 * t, 100, H - self.h - 30), bounce(300 + 60 * t, 30, W - self.w - 30))


# ---------------------------------------------------------------- video

def render(story, art_paths, cfg, cache, models, out, start=0.0, seconds=None, log=print, timeline=None):
    shots, caps, voice, bed, total, marks = timeline or build_timeline(story, cfg, cache, models, log)
    log(f"timeline: {total / 60:.1f} min, {len(shots)} shots, {total / len(shots):.1f}s each")
    out = Path(out)
    voice_wav, bed_wav = out.with_suffix(".voice.wav"), out.with_suffix(".music.wav")
    sf.write(voice_wav, voice, RATE)
    sf.write(bed_wav, bed, RATE)
    fps = cfg["fps"]
    first, last = int(start * fps), int(min(total, start + (seconds or total)) * fps)
    part = out.with_suffix(".part.mp4")
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps),
         "-i", "-", "-ss", str(start), "-i", str(voice_wav), "-ss", str(start), "-i", str(bed_wav), "-filter_complex",
         f"[1:a]asplit[v][k];[2:a]volume={cfg['music_volume']}[m];"
         "[m][k]sidechaincompress=threshold=0.02:ratio=4:attack=30:release=600[d];"
         "[v][d]amix=inputs=2:normalize=0,loudnorm=I=-15:TP=-1.5:LRA=11,aresample=48000[a]",
         "-map", "0:v", "-map", "[a]", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(cfg["crf"]),
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", str(part)],
        stdin=subprocess.PIPE)
    images = {}

    def art(i):
        if i not in images:
            for old in [k for k in images if k < i - 1]:
                del images[old]
            raw = np.asarray(Image.open(art_paths[i]).convert("RGB"))
            images[i] = (grade(raw, cfg), find_faces(raw, len(story.panels[i].cast)))
        return images[i]

    def picture(s, t):
        img, faces = art(s["panel"])
        return camera(img, framing(s, faces), (t - s["start"]) / max(0.1, s["end"] - s["start"]))

    sparkles, watermark, overlay = Sparkles(), Watermark(cfg), frame_overlay(cfg)
    si = ci = 0
    cur, cap_img = None, None
    try:
        for f in range(first, last):
            t = f / fps
            while si + 1 < len(shots) and shots[si + 1]["start"] <= t:
                si += 1
            s = shots[si]
            img = picture(s, t)
            into = t - s["start"]
            if si and into < 0.2 and s["move"] == 0:           # quick blend into each new picture
                img = cv2.addWeighted(img, into / 0.2, picture(shots[si - 1], t), 1 - into / 0.2, 0)
            sparkles.draw(img, t)
            watermark.draw(img, t)
            for layer, y, x in overlay:
                _put(img, layer, y, x)
            while ci + 1 < len(caps) and caps[ci][1] <= t:
                ci += 1
            if caps[ci][0] <= t < caps[ci][1]:
                if cur != ci:
                    cur, cap_img = ci, caption(caps[ci][2], cfg["theme_color"])
                _put(img, cap_img, CAP_Y)
            if total - t < 1.2:
                img = cv2.convertScaleAbs(img, alpha=max(0, (total - t) / 1.2))
            ff.stdin.write(img.tobytes())
            if f % (fps * 120) == 0:
                log(f"  video {t / 60:.0f}/{total / 60:.0f} min")
    finally:
        ff.stdin.close()
        code = ff.wait()
    if code:
        raise RuntimeError("ffmpeg failed")
    part.rename(out)
    voice_wav.unlink()
    bed_wav.unlink()
    if not seconds:
        out.with_suffix(".chapters.txt").write_text("".join(
            f"{int(a // 3600)}:{int(a // 60 % 60):02d}:{int(a % 60):02d} {name.split(': ', 1)[-1]}\n" for a, name in marks))
    return total, shots
