"""Turns every line into speech with Kokoro (free, runs offline on the CPU)."""
import hashlib
import re
from pathlib import Path

import numpy as np
import soundfile as sf

RATE = 24000
_engine = None


def _speak(text, voice, speed, models):
    global _engine
    if _engine is None:
        from kokoro_onnx import Kokoro
        _engine = Kokoro(str(models / "kokoro.onnx"), str(models / "voices.bin"))
    audio, rate = _engine.create(text, voice=voice, speed=speed,
                                 lang="en-gb" if voice.startswith("b") else "en-us")
    assert rate == RATE
    return audio


def _trim(a, floor=0.008, keep=0.04):
    loud = np.flatnonzero(np.abs(a) > floor)
    if not len(loud):
        return a
    k = int(keep * RATE)
    return a[max(0, loud[0] - k):loud[-1] + k]


def is_system(line, story):
    """A game-like helper that only the lead can see: its lines show in a glowing window (see render.py)."""
    return line.speaker != "N" and "holographic" in story.characters[line.speaker].look


def chime():
    """The little two-note bell of the system."""
    t = np.arange(int(0.75 * RATE)) / RATE
    out = np.zeros(len(t), np.float32)
    for start, note in ((0.0, 1318.5), (0.11, 1975.5)):
        u = np.clip(t - start, 0, None)
        for k, gain in ((1, 1.0), (2.76, 0.3), (5.4, 0.12)):
            out += (np.sin(2 * np.pi * note * k * u) * np.exp(-u * (5 + 3 * k)) * np.minimum(1, u / 0.003) * gain).astype(np.float32)
    return out * 0.17


def line_audio(line, story, cfg, cache, models):
    if is_system(line, story) and line.text.startswith("Ding."):
        rest = line.text[5:].strip()
        if not rest:
            return chime()
        return np.concatenate([chime(), line_audio(type(line)(line.speaker, rest, line.thought), story, cfg, cache, models)])
    voice, speed = cfg["narrator_voice"], cfg["speed"]
    if line.speaker != "N" and story.characters[line.speaker].voice != "-":
        voice, _, own = story.characters[line.speaker].voice.partition(":")       # "bf_isabella:0.85" speaks slower
        speed = float(own or cfg["character_speed"])
    text = line.text
    for word, sound in story.say.items():
        text = re.sub(rf"\b{re.escape(word)}\b", sound, text)
    key = hashlib.sha1(f"{voice}|{speed}|{text}".encode()).hexdigest()[:20]
    path = Path(cache) / f"{key}.wav"
    if not path.exists():
        a = _trim(np.asarray(_speak(text, voice, speed, models), dtype=np.float32))
        rms = float(np.sqrt(np.mean(a[np.abs(a) > 0.01] ** 2))) or 1.0
        a = np.clip(a * (0.11 / rms), -0.97, 0.97)   # every voice equally loud
        tmp = path.with_suffix(".part")
        sf.write(tmp, a, RATE, format="WAV", subtype="PCM_16")
        tmp.rename(path)
    a = sf.read(path, dtype="float32")[0]
    return _inner(a) if line.thought or is_system(line, story) else a


def _inner(a):
    """Makes a voice sound like it is inside somebody's head: softer top end and a short echo."""
    a = np.convolve(a, np.hanning(9) / np.hanning(9).sum(), "same") * 1.1
    out = np.concatenate([a, np.zeros(int(0.35 * RATE), np.float32)])
    for delay, gain in ((0.09, 0.32), (0.19, 0.2), (0.31, 0.11)):
        k = int(delay * RATE)
        out[k:k + len(a)] += a[:len(out) - k] * gain
    return np.clip(out, -0.97, 0.97).astype(np.float32)
