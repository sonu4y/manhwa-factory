"""Original background music: plucked strings in Chinese pentatonic scales over a soft pad."""
import numpy as np

RATE = 24000
MOOD = {  # root Hz, scale steps, seconds per beat, chance of a note on a beat
    "calm": (146.83, (0, 2, 4, 7, 9), 0.62, 0.55),
    "sad": (130.81, (0, 3, 5, 7, 10), 0.85, 0.45),
    "tense": (110.00, (0, 3, 5, 7, 10), 0.42, 0.50),
}


def _pluck(freq, seconds, rng):
    n, t = int(RATE * seconds), None
    t = np.arange(n) / RATE
    out = np.zeros(n)
    for h in range(1, 9):
        if freq * h < RATE / 2.2:
            out += np.sin(2 * np.pi * freq * h * (1 + 0.0004 * h * h) * t + rng.uniform(0, 6)) \
                   * np.exp(-t * (1.6 + 1.3 * h)) / h ** 1.2
    out[:60] *= np.linspace(0, 1, 60)
    return out * 0.3


def make(mood, seconds, seed):
    rng = np.random.default_rng(seed)
    root, scale, beat, density = MOOD[mood]
    n = int(seconds * RATE)
    out = np.zeros(n + RATE * 6)
    bar = beat * 8
    chords = [(0, 7), (scale[1], scale[3]), (scale[2] - 12, 0), (scale[3] - 12, scale[1])]
    for b in range(int(seconds / bar) + 1):                      # pad, one chord a bar
        start, ln = int(b * bar * RATE), int((bar + 1.5) * RATE)
        t = np.arange(ln) / RATE
        env = np.clip(np.minimum(t / 1.5, (t[-1] - t) / 1.5), 0, 1)
        for semi in chords[(b // 2) % 4]:
            f = root * 2 ** (semi / 12)
            tone = (np.sin(2 * np.pi * f * t) + 0.5 * np.sin(2 * np.pi * f * 1.003 * t)
                    + 0.2 * np.sin(4 * np.pi * f * t)) * env * 0.09
            end = min(len(out), start + ln)
            if end > start:
                out[start:end] += tone[:end - start]
    pos = 4
    for i in range(int(seconds / beat)):                         # melody walks the scale
        if rng.random() < density or i % 16 == 0:
            pos = int(np.clip(pos + rng.integers(-2, 3), 0, 11))
            f = root * 2 * 2 ** ((scale[pos % 5] + 12 * (pos // 5)) / 12)
            p = _pluck(f, 2.6, rng) * rng.uniform(0.5, 1)
            s = int(i * beat * RATE)
            out[s:s + len(p)] += p[:max(0, len(out) - s)]
        if mood == "tense" and i % 8 in (0, 3):                  # low heartbeat drum
            t = np.arange(int(0.4 * RATE)) / RATE
            d = np.sin(2 * np.pi * (48 * t + 6 * (1 - np.exp(-t * 18)))) * np.exp(-t * 11) * 0.4
            s = int(i * beat * RATE)
            out[s:s + len(d)] += d
    wet = out.copy()                                             # cheap echo for space
    for delay, gain in ((0.21, 0.35), (0.37, 0.25), (0.61, 0.15)):
        k = int(delay * RATE)
        wet[k:] += out[:-k] * gain
    wet = wet[:n]
    fade = min(RATE * 2, n // 2)
    wet[:fade] *= np.linspace(0, 1, fade)
    wet[-fade:] *= np.linspace(1, 0, fade)
    return (wet / (np.abs(wet).max() + 1e-9)).astype(np.float32)
