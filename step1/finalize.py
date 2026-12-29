"""Stage 4. Turn a person's labels into the named effect list.

    python -m step1.finalize data/step1/labels.csv

Writes data/step1/effects.json (every version kept, private) and
results/step1_effects.csv (names and counts only, safe to share).
"""
import argparse
import json
from pathlib import Path

import pandas as pd

KINDS = {"effect", "music", "speech", "unsure"}


def build(clips, labels):
    if labels["clip_id"].duplicated().any():
        raise ValueError("A clip is labelled twice")
    if set(labels["clip_id"]) != set(clips["clip_id"]):
        raise ValueError("Labels and clips do not cover the same set")
    bad = labels[~labels["kind"].isin(KINDS)]
    if len(bad):
        raise ValueError(f"{len(bad)} clips have no valid choice")
    labels = labels.assign(effect=labels["effect"].str.strip().str.lower())
    if ((labels["kind"] == "effect") & (labels["effect"] == "")).any():
        raise ValueError("A sound effect has no name")
    if not labels["listener"].str.strip().all():
        raise ValueError("Listener initials are missing")

    merged = clips.merge(labels, on="clip_id").sort_values("rank")
    kept = merged[merged["kind"] == "effect"]
    effects = [{"effect": name, "versions": g.to_dict("records")}
               for name, g in kept.groupby("effect", sort=False)]
    table = pd.DataFrame([{
        "effect": e["effect"],
        "versions": len(e["versions"]),
        "distinct_audio": len({v["pcm_sha1"] for v in e["versions"]}),
    } for e in effects])
    return effects, table, merged["kind"].value_counts().to_dict()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("labels")
    p.add_argument("--dir", default="data/step1")
    p.add_argument("--results", default="results")
    a = p.parse_args()
    text = {"clip_id": str}
    clips = pd.read_csv(Path(a.dir) / "clips.csv", dtype=text, keep_default_na=False)
    labels = pd.read_csv(a.labels, dtype=str, keep_default_na=False)
    effects, table, kinds = build(clips, labels)
    (Path(a.dir) / "effects.json").write_text(json.dumps(effects, indent=2))
    Path(a.results).mkdir(exist_ok=True)
    table.to_csv(Path(a.results) / "step1_effects.csv", index=False)
    print(kinds)
    print(table.to_string(index=False))
    if not 10 <= len(table) <= 20:
        print(f"NOTE: {len(table)} effects; see 'If we do not get about 15' in the decision log.")


if __name__ == "__main__":
    main()
