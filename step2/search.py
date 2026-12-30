"""Search every TikTok clip for the sound effects.

    python -m step2.search

Effects and their decoys compete in every clip (target-decoy competition). A
decoy's score counts only where it beats the effect itself, so a real use cannot
raise its own cut-off. The cut-off is the best such decoy score. If chance matches
behave like decoys, a file with two decoys gives about 0.5 false clips on average.
The results list the expected number per effect.

Safe to rerun: finished clips are kept, in a folder named after the exact effects,
detector code and settings, so results from different versions never mix.

Writes data/detector/{matches,final_cutoffs}.csv (clip numbers, so private) and
results/step2_matches.csv (counts per effect only).
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import pandas as pd

from step2 import detector, planted_test
from step2.english import decode

KEEP = 0.7  # save matches down to 70% of the test cut-off, as the final one may be lower
SAME_USE = 0.5  # seconds; matches closer than this, or than the effect lasts, are one use
MAX_PEAKS = 20  # per file and clip
_forward = _floors = None


def start(floors):
    global _forward, _floors
    planted_test.start()
    _forward = detector.Matcher([e["sound"] for e in planted_test._effects])
    _floors = floors


def search(job):
    path, out = job
    x = decode(path)
    found, best = [], {}
    for e, scores in zip(planted_test._effects, _forward.scores(x)):
        best[e["key"]] = float(scores.max(initial=0))
        if e["key"] in _floors:
            for at, score in detector.peaks(scores, KEEP * _floors[e["key"]], limit=MAX_PEAKS):
                found.append([e["key"], round(at / detector.SR, 3), round(score, 4)])
    row = {"clip": Path(path).stem, "found": found, "best": best,
           "decoy": dict(zip(best, planted_test.best_decoy(path)))}
    part = Path(out).with_suffix(".part")
    part.write_text(json.dumps(row))
    part.replace(out)


def collect(rows, effects):
    """Return (matches, cut-offs)."""
    decoy, best = pd.DataFrame([r["decoy"] for r in rows]), pd.DataFrame([r["best"] for r in rows])
    info = pd.DataFrame(effects)[["key", "effect", "recording", "seconds_long", "decoys"]]
    info = info[info["decoys"] > 0]  # without a decoy there is no fair cut-off
    info["cutoff"] = info["key"].map(decoy.where(decoy >= best, 0).max())
    info["expected_false"] = 1 / info["decoys"]
    hits = pd.DataFrame([[r["clip"], *f] for r in rows for f in r["found"]],
                        columns=["clip", "key", "seconds", "score"]).merge(info, on="key")
    hits = hits[hits["score"] > hits["cutoff"]].copy()
    # Several copies of one effect can match the same moment. Keep the one furthest above its cut-off.
    hits["ratio"] = hits["score"] / hits["cutoff"]
    kept = []
    for _, g in hits.sort_values("ratio", ascending=False).groupby(["clip", "effect"], sort=True):
        times = []
        for row in g.to_dict("records"):
            if all(abs(row["seconds"] - t) >= max(SAME_USE, row["seconds_long"]) for t in times):
                times.append(row["seconds"])
                kept.append(row)
    return pd.DataFrame(kept, columns=hits.columns), info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--audio", default="data/emotions/audio")
    p.add_argument("--out", default="data/detector")
    p.add_argument("--results", default="results")
    a = p.parse_args()
    out = Path(a.out)
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    effects = [{"key": e["key"], "effect": e["effect"], "recording": e["recording"],
                "seconds_long": len(e["sound"]) / detector.SR, "decoys": len(detector.decoys(e["sound"]))}
               for e in detector.load_effects()]
    test = pd.read_csv(out / "cutoffs.csv", dtype={"key": str}).set_index("key")["cutoff"].to_dict()
    floors = {e["key"]: test[e["key"]] for e in effects if e["decoys"]}
    version = hashlib.sha1(Path(detector.__file__).read_bytes() + json.dumps([effects, floors, KEEP]).encode())
    done = out / f"search-{version.hexdigest()[:10]}"
    done.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.audio).glob("*.flac"))
    jobs = [(str(f), str(done / f"{f.stem}.json")) for f in files if not (done / f"{f.stem}.json").exists()]
    with mp.get_context("spawn").Pool(4, start, (floors,)) as pool:
        for i, _ in enumerate(pool.imap_unordered(search, jobs, chunksize=4), 1):
            if i % 200 == 0:
                print(i, "of", len(jobs), flush=True)

    rows = [json.loads((done / f"{f.stem}.json").read_text()) for f in files]
    matches, cutoffs = collect(rows, effects)
    low = [k for k, c in zip(cutoffs["key"], cutoffs["cutoff"]) if c < KEEP * floors[k]]
    if low:
        raise SystemExit(f"Final cut-off fell below what was saved for {low}. Lower KEEP and rerun.")
    matches.to_csv(out / "matches.csv", index=False)
    cutoffs.to_csv(out / "final_cutoffs.csv", index=False)
    table = (matches.groupby("effect").agg(clips=("clip", "nunique"), uses=("clip", "size"))
             .reindex(cutoffs["effect"].unique(), fill_value=0))
    table["expected_false_clips"] = cutoffs.groupby("effect")["expected_false"].sum()
    table = table.sort_values("clips", ascending=False)
    table.to_csv(Path(a.results) / "step2_matches.csv")
    print(f"{len(rows)} clips searched, {matches['clip'].nunique()} with a match")
    print(table.to_string())
    skipped = [e["effect"] for e in effects if not e["decoys"]]
    if skipped:
        print("Not searched, because no fair cut-off exists:", skipped)


if __name__ == "__main__":
    main()
