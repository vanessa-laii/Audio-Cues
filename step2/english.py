"""Estimate how many TikTok clips are in spoken English, from a random sample.

    python -m step2.english --model <folder of a faster-whisper model>

Non-speech is cut out first, because speech recognisers invent words over music.
Writes data/emotions/language/<id>.json and language.csv (transcripts, so private),
and results/step2_english.json (counts only). Safe to rerun.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from step2.emotions_audio import has_result

MIN_WORDS = 10
MIN_PROB = 0.8
SEED = 20261230
_model = None


def count_words(text):
    return len(re.findall(r"[^\W_]+(?:['’][^\W_]+)*", text))


def is_english(row, min_prob=MIN_PROB):
    return row["language"] == "en" and row["probability"] >= min_prob and row["words"] >= MIN_WORDS


def wilson(k, n, z=1.96):
    """95% range for a proportion."""
    p, d = k / n, 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def start(model_dir):
    global _model
    from faster_whisper import WhisperModel
    _model = WhisperModel(model_dir, device="cpu", compute_type="int8", cpu_threads=1, local_files_only=True)


def decode(path):
    # Not left to faster-whisper: its audio reader breaks with current PyAV.
    raw = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-ac", "1", "-ar", "16000",
                          "-f", "f32le", "-"], capture_output=True, check=True, timeout=120).stdout
    return np.frombuffer(raw, dtype=np.float32)


def analyse(job):
    """Detect language on the speech only, then transcribe if it is English."""
    clip, path, out = job
    row = recognise(clip, decode(path))
    part = Path(out).with_suffix(".part")
    part.write_text(json.dumps(row), encoding="utf-8")
    part.replace(out)


def recognise(clip, sound):
    segments, info = _model.transcribe(
        sound, vad_filter=True, beam_size=1, temperature=0, condition_on_previous_text=False)
    row = {"clip": clip, "speech_seconds": round(info.duration_after_vad, 2),
           "language": info.language, "probability": round(info.language_probability, 4), "words": 0, "text": ""}
    if info.duration_after_vad == 0:
        return {**row, "language": "none", "probability": 0.0}
    if info.language == "en":  # segments are only computed when read, so other languages stay cheap
        good = [s.text.strip() for s in segments if s.no_speech_prob < 0.6
                and s.avg_logprob > -1.0 and s.compression_ratio <= 2.4]
        row["text"] = " ".join(good)
        row["words"] = count_words(row["text"])
    return row


def summarise(rows, population):
    n = len(rows)
    english = rows[rows.apply(is_english, axis=1)]
    low, high = wilson(len(english), n)
    return {
        "population": population, "sample": n, "seed": SEED,
        "rule": {"language": "en", "min_probability": MIN_PROB, "min_words": MIN_WORDS},
        "english": len(english), "share": round(len(english) / n, 4),
        "share_95": [round(low, 4), round(high, 4)],
        "estimated_english_clips": round(len(english) / n * population),
        "estimated_95": [round(low * population), round(high * population)],
        "english_at_other_cutoffs": {str(p): int(rows.apply(is_english, axis=1, min_prob=p).sum())
                                     for p in (0.5, 0.9, 0.95)},
        "top_languages": rows["language"].value_counts().head(10).to_dict(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--dir", default="data/emotions")
    p.add_argument("--results", default="results")
    p.add_argument("--sample", type=int, default=500)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if not (Path(a.model) / "model.bin").exists():
        raise SystemExit(f"No model in {a.model}")
    folder = Path(a.dir)
    audio_dir, out_dir = folder / "audio", folder / "language"
    out_dir.mkdir(exist_ok=True)
    clips = pd.read_csv(folder / "clips.csv", dtype={"clip": str})["clip"]
    if not all(has_result(audio_dir, c) for c in clips):
        raise SystemExit("Audio is not complete, so the total would be wrong. Rerun step2.emotions_audio.")
    have = [c for c in clips if (audio_dir / f"{c}.flac").exists()]
    sample = pd.Series(have).sample(a.sample, random_state=SEED).tolist()

    jobs = [(c, str(audio_dir / f"{c}.flac"), str(out_dir / f"{c}.json")) for c in sample
            if not (out_dir / f"{c}.json").exists()]
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")  # inherited by the workers
    with mp.get_context("spawn").Pool(a.workers, start, (a.model,)) as pool:
        for i, _ in enumerate(pool.imap_unordered(analyse, jobs), 1):
            if i % 50 == 0:
                print(i, "of", len(jobs), flush=True)

    rows = pd.DataFrame([json.loads((out_dir / f"{c}.json").read_text(encoding="utf-8")) for c in sample])
    rows.to_csv(folder / "language.csv", index=False)
    summary = {**summarise(rows, len(have)), "tiktok_clips": len(clips), "model": Path(a.model).name}
    Path(a.results).mkdir(exist_ok=True)
    (Path(a.results) / "step2_english.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
