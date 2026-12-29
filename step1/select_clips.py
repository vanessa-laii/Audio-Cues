"""Stage 2. Filter, rank, and walk down the ranking until 50 links work.

    python -m step1.select_clips data/raw/<file>

Writes data/step1/{clips.csv, attempts.csv, summary.json} and the audio.
clips.csv is withheld if any link failed temporarily, because skipping it would
swap in a less popular clip. Rerun later, or pass --accept-unresolved.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path

import pandas as pd
import requests

from step1 import audio
from step1.metadata import FIELDS, MAX_SECONDS, filter_and_rank, load_schema, load_table, normalise


MAX_FAILS_IN_A_ROW = 20  # more likely an outage than 20 bad links


def collect(ranked, audio_dir, session, target):
    audio_dir.mkdir(parents=True, exist_ok=True)
    good, attempts, streak = [], [], 0
    for row in ranked.to_dict("records"):
        if len(good) == target:
            break
        path = audio_dir / row["clip_id"]
        try:
            if not path.exists():
                part = path.with_suffix(".part")
                part.write_bytes(audio.download(row["url"], session))
                part.replace(path)  # so an interrupted write is never reused
            x = audio.decode(path)
            audio.check(x, MAX_SECONDS)
        except (audio.Dead, audio.Unresolved) as e:
            path.unlink(missing_ok=True)
            attempts.append({**row, "status": type(e).__name__.lower(), "reason": str(e)})
            streak = streak + 1 if isinstance(e, audio.Unresolved) else 0
            if streak == MAX_FAILS_IN_A_ROW:
                break
            continue
        streak = 0
        attempts.append({**row, "status": "ok", "reason": ""})
        good.append({**row, "decoded_seconds": round(len(x) / audio.SR, 3),
                     "pcm_sha1": hashlib.sha1(x.tobytes()).hexdigest()})
    return pd.DataFrame(good), pd.DataFrame(attempts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("metadata")
    p.add_argument("--schema", default="step1/schema.json")
    p.add_argument("--out", default="data/step1")
    p.add_argument("--target", type=int, default=50)
    p.add_argument("--revision", required=True, help="dataset commit the file came from")
    p.add_argument("--accept-unresolved", action="store_true")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "clips.csv").unlink(missing_ok=True)  # never leave a stale list behind

    schema = load_schema(a.schema)
    table = normalise(load_table(a.metadata, [schema[f] for f in FIELDS]), schema)
    ranked, log = filter_and_rank(table, schema["sfx_value"])
    session = requests.Session()
    session.headers["User-Agent"] = "sfx-research/0.1 (non-commercial research)"
    clips, attempts = collect(ranked, out / "audio", session, a.target)

    attempts.to_csv(out / "attempts.csv", index=False)
    summary = {
        "run_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "metadata_file": Path(a.metadata).name,
        "metadata_sha256": hashlib.sha256(Path(a.metadata).read_bytes()).hexdigest(),
        "dataset_revision": a.revision,
        "schema": schema,
        "filters": log,
        "rows_with_a_null_flag": int(table["null_flags"].sum()),
        "attempts": attempts["status"].value_counts().to_dict() if len(attempts) else {},
        "selected": len(clips),
        "selected_with_a_null_flag": int(clips["null_flags"].sum()) if len(clips) else 0,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if summary["attempts"].get("unresolved") and not a.accept_unresolved:
        raise SystemExit("Some links failed temporarily. See attempts.csv. No clip list written.")
    if len(clips) < a.target:
        raise SystemExit(f"Only {len(clips)} of {a.target} clips found. No clip list written.")
    clips.to_csv(out / "clips.csv", index=False)


if __name__ == "__main__":
    main()
