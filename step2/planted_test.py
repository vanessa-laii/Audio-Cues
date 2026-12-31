"""Test the detector on effects hidden in real clips, before any real search.

    python -m step2.planted_test

1. Search 1,000 random TikTok clips for decoys. The best decoy score becomes
   that effect's cut-off.
2. Hide each effect in random clips at set volumes, compress the result as an
   upload would, and count how often it is found at the right time.

Writes data/detector/{cutoffs,planted}.csv and results/step2_detector_test.csv.
"""
import argparse
import multiprocessing as mp
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from step2 import detector
from step2.english import decode

SEED = 20261231
# (label, effect level against the clip at that moment in dB, playback speed, share of the effect kept)
CONDITIONS = [("quiet", -10, 1.0, 1.0), ("equal", 0, 1.0, 1.0), ("loud", 10, 1.0, 1.0),
              ("equal, cut to 60%", 0, 1.0, 0.6), ("equal, 2% faster", 0, 1.02, 1.0),
              ("equal, 6% faster", 0, 1.06, 1.0)]
AAC_DELAY = 1024  # samples the encoder adds at the start
TOLERANCE = detector.SR // 10  # found means within 0.1 s of the true start
_effects = _decoys = _owner = None


def start():
    global _effects, _decoys, _owner
    _effects = detector.load_effects()
    pairs = [(k, d) for k, e in enumerate(_effects) for d in detector.decoys(e["sound"])]
    _owner = [k for k, _ in pairs]
    _decoys = detector.Matcher([d for _, d in pairs])


def best_decoy(path):
    best = [0.0] * len(_effects)
    for k, s in zip(_owner, _decoys.scores(decode(path))):
        best[k] = max(best[k], float(s.max(initial=0)))
    return best


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def plant(clip, sound, level_db, speed, keep, rng):
    """Return the clip with the sound added, and the start sample.

    The true start falls between two samples, as it would in a real edit.
    """
    if speed != 1:
        sound = detector.change_speed(sound, speed)
    sound = sound[:int(len(sound) * keep)]
    size = len(sound) + 64
    shift = np.exp(-2j * np.pi * np.fft.rfftfreq(size) * rng.random())
    sound = np.fft.irfft(np.fft.rfft(sound, size) * shift, size).astype(np.float32)
    at = int(rng.integers(0, len(clip) - len(sound) + 1))
    around = max(rms(clip[at:at + len(sound)]), 0.1 * rms(clip), 1e-4)
    mix = clip.copy()
    mix[at:at + len(sound)] += sound * around / rms(sound) * 10 ** (level_db / 20)
    return mix / max(1.0, np.abs(mix).max()), at


def compress(x):
    """Encode as 64 kbps AAC and decode again."""
    raw = ["-f", "f32le", "-ar", str(detector.SR), "-ac", "1"]
    a = subprocess.run(["ffmpeg", "-v", "error", *raw, "-i", "-", "-c:a", "aac", "-b:a", "64k", "-f", "adts", "-"],
                       input=x.astype(np.float32).tobytes(), capture_output=True, check=True).stdout
    b = subprocess.run(["ffmpeg", "-v", "error", "-f", "aac", "-i", "-", *raw, "-"],
                       input=a, capture_output=True, check=True).stdout
    return np.frombuffer(b, dtype=np.float32)[AAC_DELAY:]


def trial(job):
    k, path, label, level, speed, keep, seed = job
    e = _effects[k]
    mix, at = plant(decode(path), e["sound"], level, speed, keep, np.random.default_rng(seed))
    s = detector.Matcher([e["sound"]]).scores(compress(mix))[0]
    # A sped-up copy can line up anywhere between its start and its end.
    early = TOLERANCE + int(len(e["sound"]) * (1 - 1 / speed))
    near = s[max(0, at - early):at + TOLERANCE]
    return {"key": e["key"], "effect": e["effect"], "recording": e["recording"], "condition": label,
            "score": float(near.max()) if len(near) else 0.0}


def report(rows, cutoffs):
    """Share found per recording and overall. Effects with no decoy have no fair
    cut-off, so they are left out instead of counting as always found."""
    rows = rows.merge(cutoffs.loc[cutoffs["decoys"] > 0, ["key", "cutoff"]], on="key")
    rows["found"] = rows["score"] > rows["cutoff"]
    order = [c[0] for c in CONDITIONS if c[0] in set(rows["condition"])]
    table = rows.pivot_table(index=["effect", "recording"], columns="condition", values="found", aggfunc="mean")[order]
    return table, rows.groupby("condition")["found"].mean()[order]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", type=int, default=1000)
    p.add_argument("--trials", type=int, default=10, help="per effect and condition")
    p.add_argument("--audio", default="data/emotions/audio")
    p.add_argument("--clips-csv", default="data/emotions/clips.csv")
    p.add_argument("--out", default="data/detector")
    p.add_argument("--results", default="results")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    rng = np.random.default_rng(SEED)
    files = sorted(str(f) for f in Path(a.audio).glob("*.flac"))
    picked = rng.permutation(files)
    calibration, hosts = picked[:a.clips], picked[a.clips:]
    effects = detector.load_effects()

    with mp.get_context("spawn").Pool(4, start) as pool:
        decoy = np.array(pool.map(best_decoy, calibration, chunksize=10))
        cutoffs = pd.DataFrame({"key": [e["key"] for e in effects], "effect": [e["effect"] for e in effects],
                                "recording": [e["recording"] for e in effects],
                                "seconds": [round(len(e["sound"]) / detector.SR, 2) for e in effects],
                                "decoys": [len(detector.decoys(e["sound"])) for e in effects],
                                "cutoff": decoy.max(axis=0), "typical": np.median(decoy, axis=0)})
        cutoffs.to_csv(out / "cutoffs.csv", index=False)
        print("cut-offs done", flush=True)
        # Effects last up to 5 s, so hide them only in clips of 8 s or more.
        seconds = pd.read_csv(a.clips_csv, dtype={"clip": str}).set_index("clip")["duration_sec"]
        long_hosts = [f for f in hosts if seconds[Path(f).stem] >= 8]
        jobs = [(k, str(rng.choice(long_hosts)), *c, int(rng.integers(2 ** 31)))
                for k in range(len(effects)) for c in CONDITIONS for _ in range(a.trials)]
        rows = pd.DataFrame(pool.map(trial, jobs, chunksize=10))

    rows.to_csv(out / "planted.csv", index=False)
    table, overall = report(rows, cutoffs)
    table.round(2).to_csv(Path(a.results) / "step2_detector_test.csv")
    print(table.round(2).to_string())
    print(overall.round(3).to_string())


if __name__ == "__main__":
    main()
