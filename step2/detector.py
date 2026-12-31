"""Find copies of known sound effects inside longer audio.

Each effect is slid along the clip and compared at every moment (normalised
correlation, 0 to 1). Clip and effect are first filtered so that all of the
clip's frequencies are about equally loud. That is the standard way to pick a
known sound out of louder speech or music.

Decoys show what a false match looks like: the same effect played backwards, and
the same effect pitched up by 12%. Neither should occur in real clips.
"""
import json
from pathlib import Path

import numpy as np
from scipy.fft import irfft, rfft
from scipy.ndimage import uniform_filter1d

from step1 import audio

SR = audio.SR
N = 2 ** 19  # samples handled at once, about 33 s
MARGIN = 1600  # 0.1 s spare, so the filter's ringing cannot wrap round
SMOOTH_HZ = 50
RING = 400  # samples either side of the effect where the filter spreads its energy
HALF = np.exp(-1j * np.pi * np.arange(N // 2 + 1) / N).astype(np.complex64)  # half a sample later


def load_effects(folder="data/step1"):
    """One entry per distinct audio file: name, recording number and sound."""
    folder, seen, out = Path(folder), set(), []
    for e in json.loads((folder / "effects.json").read_text()):
        for v in e["versions"]:
            if v["pcm_sha1"] in seen:
                continue
            seen.add(v["pcm_sha1"])
            out.append({"key": v["clip_id"], "effect": e["effect"], "recording": v["recording"],
                        "sound": audio.trim(audio.decode(folder / "audio" / v["clip_id"]))})
    return out


def change_speed(sound, speed):
    return np.interp(np.arange(0, len(sound) - 1, speed), np.arange(len(sound)), sound).astype(np.float32)


def decoys(sound):
    """Decoys for one effect. Any that still matches the effect is left out:
    a plain beep, for example, sounds the same backwards."""
    padded = np.pad(sound, SR)
    options = [sound[::-1], change_speed(sound, 1.12)]
    return [d for d, s in zip(options, Matcher(options).scores(padded)) if s.max() < 0.5]


class Matcher:
    def __init__(self, sounds):
        self.lengths = [len(s) for s in sounds]
        self.spectra = [rfft(np.asarray(s, np.float32), N) for s in sounds]
        self.hop = N - max(self.lengths) - MARGIN

    def scores(self, x):
        """For each sound, its match score at every possible start sample of x."""
        x = np.asarray(x, np.float32)
        out = [np.zeros(max(0, len(x) - n + 1), np.float32) for n in self.lengths]
        for start in range(0, max(1, len(x)), self.hop):
            part = x[start:start + N - MARGIN]
            if not np.any(part):
                continue
            spectrum = rfft(part, N)
            size = np.abs(spectrum)
            level = uniform_filter1d(size, int(SMOOTH_HZ * N / SR), mode="nearest")
            flat = 1 / (level + 1e-3 * level.max())
            flattened = irfft(spectrum * flat, N)
            energy = np.concatenate([[0], np.cumsum(flattened.astype(np.float64) ** 2)])
            quiet = 1e-3 * energy[-1] / len(part)  # keeps near-silence from scoring
            weighted = spectrum * flat ** 2
            for k, (n, s) in enumerate(zip(self.lengths, self.spectra)):
                last = min(len(part) - n + 1, self.hop if start + self.hop < len(x) else N)
                if last <= 0:
                    continue
                product = weighted * np.conj(s)
                match = np.maximum(np.abs(irfft(product, N)[:last]),
                                   np.abs(irfft(product * np.conj(HALF), N)[:last]))
                first = np.arange(last)
                local = energy[np.minimum(first + n + RING, N)] - energy[np.maximum(first - RING, 0)]
                own = 2 * np.sum((np.abs(s) * flat).astype(np.float64) ** 2) / N
                out[k][start:start + last] = match / np.sqrt(own * (local + quiet * n))
        return out


def peaks(score, cutoff, gap=SR // 2, limit=None):
    """Best start samples with a score of at least cutoff, at least gap apart."""
    score, found = score.copy(), []
    while len(score) and score.max() >= cutoff and score.max() > 0 and len(found) != limit:
        i = int(score.argmax())
        found.append((i, float(score[i])))
        score[max(0, i - gap):i + gap] = 0
    return sorted(found)
