"""Lays pictures, voices, captions and music on a timeline and encodes the video.

The look: a TV anime. Full-screen pictures with a camera that moves through their depth, a new shot every
couple of seconds, fast whip cuts now and then, two-line white captions and a faint channel name in the middle.
"""
import math
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from . import animate, depth, music
from .voice import RATE, is_system, line_audio

W, H = 1920, 1080
CAP_Y, CAP_H = 896, 148
ASSETS = Path(__file__).parent.parent / "assets"
FONT = ASSETS / "Montserrat-Bold.ttf"
MARK_FONT = ASSETS / "Montserrat-BlackItalic.ttf"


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


def subtitles(parts, times, limit=76):
    """Joins the small pieces into captions of up to two lines: (start, end, text).

    Short sentences share a caption. A long one is split into even pieces, so no word is left on its own.
    """
    sentences, cur = [], []
    for k, part in enumerate(parts):
        cur.append(k)
        if re.search(r"[.!?][\"']?$", part) or k == len(parts) - 1:
            sentences.append(cur)
            cur = []

    def text(ks):
        return " ".join(parts[k] for k in ks)

    groups = []
    for ks in sentences:
        n = -(-len(text(ks)) // limit)
        if n == 1 and groups and len(text(groups[-1])) + 1 + len(text(ks)) <= limit:
            groups[-1] = groups[-1] + ks
            continue
        while n > 1 and len(ks) > 1:
            goal = len(text(ks)) / n
            cut = min(range(1, len(ks)), key=lambda c: abs(len(text(ks[:c])) - goal) - 6 * parts[ks[c - 1]].endswith(","))
            groups.append(ks[:cut])
            ks, n = ks[cut:], n - 1
        groups.append(ks)
    return [(times[g[0]], times[g[-1] + 1], text(g)) for g in groups]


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
            for li, line in enumerate(p.lines):
                a = line_audio(line, story, cfg, cache, models)
                if is_system(line, story):
                    said = re.sub(r"^Ding\.\s*", "", line.text) or "Honey detected."
                    caps.append((t, t + len(a) / RATE, said, "system"))
                    starts.append(t)
                    parts = None
                else:
                    parts = caption_chunks(line.text)
                if parts:
                    w = np.cumsum([0] + [_weight(x) for x in parts])
                    voiced = _voiced_map(a)
                    at = np.interp(w / w[-1] * voiced[-1], voiced, np.arange(len(voiced)) / 100)
                    starts += [t + x for x in at[:-1]]
                    caps += [(t + a0, t + a1, text) for a0, a1, text in subtitles(parts, at)]
                gap = cfg["chapter_gap"] if pi == len(ch.panels) - 1 else cfg["gap"]
                if li + 1 < len(p.lines) and p.lines[li + 1].speaker != line.speaker:
                    gap = cfg["speaker_gap"]                   # a short breath before somebody else speaks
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
                shots.append(dict(start=s, panel=idx, move=j, people=len(p.cast), whip=j == 0 and idx % 5 == 3,
                                  rain=bool(re.search(r"\brain\b|storm", p.desc)) and "elevator" not in p.desc))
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
    gray, groups = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), []
    for sw in (240, 360, 520):                                 # look several ways, also tilted, and trust what agrees
        sh = sw * h // w
        small = cv2.equalizeHist(cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA))
        for angle in (-20, 0, 20):
            turn = cv2.getRotationMatrix2D((sw / 2, sh / 2), angle, 1)
            back = cv2.invertAffineTransform(turn)
            turned = cv2.warpAffine(small, turn, (sw, sh), borderMode=cv2.BORDER_REPLICATE)
            for x, y, s, _ in _cascade.detectMultiScale(turned, 1.05, 2, minSize=(sh // 5, sh // 5)):
                cx, cy = back @ (x + s / 2, y + s / 2, 1)
                hit = (cx / sw, cy / sh, s / sh)
                for g in groups:
                    m = np.median(g, 0)
                    if abs(m[0] - hit[0]) < 0.09 and abs(m[1] - hit[1]) < 0.16 and 0.6 < hit[2] / m[2] < 1.6:
                        g.append(hit)
                        break
                else:
                    groups.append([hit])
    keep = []
    for g in sorted(groups, key=len, reverse=True):
        f = tuple(float(v) for v in np.median(g, 0))
        if len(g) >= 3 and len(keep) < people and f[1] < 0.72 and all(abs(f[0] - k[0]) > 0.15 for k in keep):
            keep.append(f)
    return sorted(keep)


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
        d = 0.03 * flip / z
        if s > 0.42 and j % 2:                                 # the face already fills the picture: go in to the eyes
            return (x - d, y - .02, 1.95), (x + d, y - .02, 2.05)
        y = y + 0.10 / z
        return ((x - d, y, z), (x + d, y, z * 1.05)) if j % 2 else ((x, y + .03, z * 1.06), (x, y - .01, z))
    if shot["people"] and j % 2:                               # face not found: stay near the middle and high
        return (.5 - .03 * flip, .36, 1.48), (.5 + .03 * flip, .36, 1.54)
    if shot["people"]:
        return (.5 - .04 * flip, .36, 1.22), (.5 + .04 * flip, .34, 1.27)
    spots = [(.36, .42), (.64, .5), (.5, .62), (.5, .38)]
    x, y = spots[(i + j) % 4]
    return (x - .03 * flip, y, 1.45), (x + .03 * flip, y, 1.52)


_grid = np.meshgrid(np.arange(W // 4, dtype=np.float32) * 4, np.arange(H // 4, dtype=np.float32) * 4)


def camera(img, depth, view, u, t, flip):
    """One frame. Near things move more than far ones, so a still picture gains depth."""
    u, t = float(u), float(t)                                  # numpy numbers would turn the maps into 64 bit
    e = u * 0.65 + (1 - (1 - min(u, 1)) ** 2) * 0.35           # starts quick, then keeps drifting
    cx, cy, z = (a + (b - a) * e for a, b in zip(*view))
    h, w = img.shape[:2]
    s = max(W / w, H / h) * z
    vw, vh = W / s, H / s
    x = min(max(cx * w - vw / 2, 0), w - vw)
    y = min(max(cy * h - vh / 2, 0), h - vh)
    gx, gy = _grid[0] / s + x, _grid[1] / s + y
    near = cv2.remap(depth, gx * depth.shape[1] / w, gy * depth.shape[0] / h, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)
    sway, push = 16 * flip * (e - 0.5) * 2 / s, 0.030 * (e - 0.5)
    breath = 2.4 * math.sin(t * 1.7) / s                        # a slow rise and fall of whoever is in front
    gx = gx - near * sway - (gx - x - vw / 2) * near * push
    gy = gy - near * breath - (gy - y - vh / 2) * near * push
    mx, my = cv2.resize(gx, (W, H), interpolation=cv2.INTER_LINEAR), cv2.resize(gy, (W, H), interpolation=cv2.INTER_LINEAR)
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def clip_for(shot, clips, i_path):
    """The moving version of a shot: whole picture and close-up take turns. None when it isn't animated."""
    if not clips:
        return None
    stem = Path(i_path).stem
    want = Path(clips) / f"{stem}_{'b' if shot['move'] % 2 and shot['people'] else 'a'}.mp4"
    return want if want.exists() else None


def clip_frame(frames, shot, into, faces):
    """The clip at `into` seconds, filling the screen. A clip seen before comes back closer, using its later part."""
    length, own = max(0.1, shot["end"] - shot["start"]), len(frames) / animate.FPS
    again = shot["move"] >= (2 if shot["people"] else 1)
    if length >= own:                                          # long shot: slow the clip down to fill it
        k = into / length * len(frames)
    else:
        k = (into + (own - length if again else 0)) * animate.FPS
    img = frames[int(np.clip(k, 0, len(frames) - 1))]
    h, w = img.shape[:2]
    zoom, x, y = 1.0, .5, .5
    if again:
        zoom = 1.28 if shot["move"] % 2 == 0 else 1.15
        x, y = faces[(shot["move"] // 2) % len(faces)][:2] if faces and shot["move"] % 2 == 0 else (.5, .45)
    zoom *= 1 + 0.03 * into / length
    s = max(W / w, H / h) * zoom
    cx = float(np.clip(x * w * s, W / 2, w * s - W / 2)) - W / 2
    cy = float(np.clip(y * h * s, H / 2, h * s - H / 2)) - H / 2
    return cv2.warpAffine(img, np.float32([[s, 0, -cx], [0, s, -cy]]), (W, H), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def whip(img, amount):
    """Sideways motion blur for a fast cut."""
    k = max(1, int(260 * amount)) // 8 | 1
    small = cv2.blur(cv2.resize(img, (W // 8, H // 8), interpolation=cv2.INTER_AREA), (k, 1))
    return cv2.addWeighted(cv2.resize(small, (W, H)), min(1, amount * 2.5), img, max(0, 1 - amount * 2.5), 0)


class Rain:
    """Falling streaks for pictures that are set in the rain."""

    def __init__(self, seed=3, count=170):
        rng = np.random.default_rng(seed)
        self.drops = [(rng.uniform(0, W * 1.1), rng.uniform(0, H * 1.3), rng.uniform(1500, 2600), rng.uniform(26, 70),
                       int(rng.integers(1, 3))) for _ in range(count)]

    def draw(self, frame, t):
        light = np.zeros((H, W), np.uint8)
        for x, y, v, n, thick in self.drops:
            y = (y + v * t) % (H * 1.3) - H * 0.15
            x = x - y * 0.12
            cv2.line(light, (int(x), int(y)), (int(x - n * 0.12), int(y + n)), 78, thick, cv2.LINE_AA)
        cv2.add(frame, cv2.merge([light] * 3), dst=frame)


def grade(img, cfg, soft=False):
    """Slightly deeper contrast and colour, and crisp outlines. soft: only the colour, for shots that are crisp already."""
    if soft:
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        hsv[..., 1] = cv2.convertScaleAbs(hsv[..., 1], alpha=1 + (cfg["color_richness"] - 1) / 2)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    levels = np.clip((np.arange(256) - 6) * 255 / 243, 0, 255) / 255
    levels = ((levels * 0.88 + (3 * levels ** 2 - 2 * levels ** 3) * 0.12) * 255).astype(np.uint8)
    out = cv2.LUT(img, levels)
    out = cv2.addWeighted(out, 1.45, cv2.GaussianBlur(out, (0, 0), 2.2), -0.45, 0)
    hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV)
    hsv[..., 1] = cv2.convertScaleAbs(hsv[..., 1], alpha=cfg["color_richness"])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


# ---------------------------------------------------------------- overlays

def _layer(im):
    a = np.asarray(im, np.uint16)
    al = a[..., 3:4]
    return (a[..., :3] * al // 255).astype(np.uint8), np.repeat(255 - al, 3, 2).astype(np.uint8)


def _put(frame, layer, y=0, x=0):
    rgb, inv = layer
    h, w = rgb.shape[:2]
    part = frame[y:y + h, x:x + w]
    frame[y:y + h, x:x + w] = cv2.add(cv2.multiply(part, inv, scale=1 / 255), rgb)


def caption(text):
    """White text with a dark outline, on one or two centred lines."""
    font = ImageFont.truetype(str(FONT), 46)
    words, lines = text.split(), [text]
    if len(text) > 42 and len(words) > 1:                      # split where the two lines come out most even
        k = min(range(1, len(words)), key=lambda k: abs(font.getlength(" ".join(words[:k])) - font.getlength(" ".join(words[k:]))))
        lines = [" ".join(words[:k]), " ".join(words[k:])]
    im = Image.new("RGBA", (W, CAP_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for i, line in enumerate(lines):
        y = CAP_H - 38 - 57 * (len(lines) - 1 - i)
        d.text((W / 2, y), line, font=font, fill="white", anchor="mm", stroke_width=4, stroke_fill="black")
    return _layer(im)


HOLO_W = 1000


def system_window(text, name="SYSTEM"):
    """The blue holographic window, as (light to add, how much of the picture shows through, height)."""
    big, small = ImageFont.truetype(str(FONT), 42), ImageFont.truetype(str(FONT), 26)
    lines, cur = [], ""
    for word in text.split():
        if cur and big.getlength(cur + " " + word) > HOLO_W - 110:
            lines.append(cur)
            cur = word
        else:
            cur = (cur + " " + word).strip()
    lines.append(cur)
    h, pad = 118 + 56 * len(lines), 30
    im = Image.new("RGBA", (HOLO_W + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    x0, y0, x1, y1 = pad, pad, pad + HOLO_W, pad + h
    d.rounded_rectangle([x0, y0, x1, y1], 14, outline=(70, 190, 255, 255), width=12)
    im = im.filter(ImageFilter.GaussianBlur(11))                                       # the glow around it
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([x0, y0, x1, y1], 14, fill=(6, 40, 92, 185), outline=(120, 220, 255, 255), width=3)
    for y in range(y0 + 6, y1 - 4, 5):
        d.line([x0 + 4, y, x1 - 4, y], fill=(18, 66, 128, 185))
    for x, y, sx, sy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        d.line([x - 8 * sx, y + 44 * sy, x - 8 * sx, y - 8 * sy, x + 44 * sx, y - 8 * sy], fill=(190, 245, 255, 255), width=5)
    d.text((x0 + 34, y0 + 38), name, font=small, fill=(130, 225, 255, 255), anchor="lm")
    d.line([x0 + 34, y0 + 64, x1 - 34, y0 + 64], fill=(90, 200, 255, 220), width=2)
    for k in range(3):
        d.rectangle([x1 - 90 + 20 * k, y0 + 32, x1 - 80 + 20 * k, y0 + 42], fill=(130, 225, 255, 255))
    for i, line in enumerate(lines):
        d.text((x0 + 34, y0 + 100 + 56 * i), line, font=big, fill=(240, 252, 255, 255), anchor="lm")
    return im


def put_window(frame, im, into, left):
    """Opens the window like a screen switching on, lets it float a little, and closes it."""
    grow = min(1, into / 0.16, max(0.0, left) / 0.12)
    if grow <= 0.05:
        return
    if grow < 1:
        im = im.resize((im.width, max(2, int(im.height * grow))), Image.BILINEAR)
    y = int(H - 190 - im.height / 2 + 5 * math.sin(into * 2.2))          # below the faces, where captions go otherwise
    _put(frame, _layer(im), min(y, H - im.height), (W - im.width) // 2)


def frame_overlay(cfg):
    """The faint channel name in the middle, and assets/logo.png as a round logo in the corner."""
    layers = []
    name = cfg.get("watermark_text", "").split()
    if name:
        im = Image.new("RGBA", (700, 200), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.text((350, 78), name[0], font=ImageFont.truetype(str(MARK_FONT), 118), fill="white", anchor="mm",
               stroke_width=2, stroke_fill="black")
        small = ImageFont.truetype(str(MARK_FONT), 40)
        rest = " ".join(name[1:])
        for i, letter in enumerate(rest):
            d.text((350 + (i - (len(rest) - 1) / 2) * 62, 164), letter, font=small, fill="white", anchor="mm",
                   stroke_width=1, stroke_fill="black")
        opacity = cfg.get("watermark_opacity", 0.12)
        im.putalpha(im.getchannel("A").point(lambda a: int(a * opacity)))
        layers.append((_layer(im), H // 2 - 100, W // 2 - 350))
    logo = ASSETS / "logo.png"
    if logo.exists() and cfg.get("show_logo", True):
        n, edge, s = 258, 9, 3                               # flush in the corner, like the reference
        inner = n - 2 * edge
        badge = Image.new("RGBA", (n * s, n * s), (0, 0, 0, 0))
        ImageDraw.Draw(badge).ellipse([0, 0, n * s - 1, n * s - 1], fill=cfg.get("logo_ring_color", "#e60012"))
        im = Image.open(logo).convert("RGBA").resize((inner * s, inner * s), Image.LANCZOS)
        hole = Image.new("L", im.size, 0)
        ImageDraw.Draw(hole).ellipse([0, 0, inner * s - 1, inner * s - 1], fill=255)
        im.putalpha(ImageChops.multiply(im.getchannel("A"), hole))
        badge.alpha_composite(im, (edge * s, edge * s))
        layers.append((_layer(badge.resize((n, n), Image.LANCZOS)), 0, W - n))
    return layers


# ---------------------------------------------------------------- video

def render(story, art_paths, cfg, cache, models, out, start=0.0, seconds=None, log=print, timeline=None, clips=None):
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
    images, playing = {}, {}
    moving = [clip_for(s, clips, art_paths[s["panel"]]) for s in shots]
    if clips:
        log(f"{sum(m is not None for m in moving)} of {len(shots)} shots are animated")

    def art(i, still):
        if i not in images:
            for old in [k for k in images if k < i - 1]:
                del images[old]
            raw = np.asarray(Image.open(art_paths[i]).convert("RGB"))
            images[i] = [grade(raw, cfg), None, find_faces(raw, len(story.panels[i].cast))]
        if still and images[i][1] is None:
            images[i][1] = depth.depth_map(art_paths[i])
        return images[i]

    def picture(n, t):
        s, path = shots[n], moving[n]
        img, near, faces = art(s["panel"], path is None)
        if path is not None:
            if playing.get("path") != path:
                playing.update(path=path, frames=[grade(f, cfg, soft=True) for f in animate.load_clip(path)])
            return clip_frame(playing["frames"], s, t - s["start"], faces)
        frame = camera(img, near, framing(s, faces), (t - s["start"]) / max(0.1, s["end"] - s["start"]), t,
                       1 if (s["panel"] + s["move"]) % 2 else -1)
        if s["rain"]:
            rain.draw(frame, t)
        return frame

    rain, overlay = Rain(), frame_overlay(cfg)
    si = ci = 0
    cur, cap_img = None, None
    try:
        for f in range(first, last):
            t = f / fps
            while si + 1 < len(shots) and shots[si + 1]["start"] <= t:
                si += 1
            s = shots[si]
            img = picture(si, t)
            into = t - s["start"]
            if s["whip"] and into < 0.17:                      # blurs out of the old shot and into the new one
                img = whip(img, 1 - into / 0.17)
            elif si + 1 < len(shots) and shots[si + 1]["whip"] and shots[si + 1]["start"] - t < 0.13:
                img = whip(img, 1 - (shots[si + 1]["start"] - t) / 0.13)
            for layer, y, x in overlay:
                _put(img, layer, y, x)
            while ci + 1 < len(caps) and caps[ci][1] <= t:
                ci += 1
            if caps[ci][0] <= t < caps[ci][1]:
                window = len(caps[ci]) > 3
                if cur != ci:
                    cur, cap_img = ci, (system_window if window else caption)(caps[ci][2])
                if window:
                    put_window(img, cap_img, t - caps[ci][0], caps[ci][1] - t)
                else:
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
