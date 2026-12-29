"""Load MemeEffect metadata, apply the plan's filters, and rank by play count.

The rules are strict on purpose: an unexpected value raises instead of being
silently kept or dropped, because it would change which effects are studied.
"""
import hashlib
import json
from pathlib import Path

import pandas as pd

MAX_SECONDS = 5.0
FIELDS = ["title", "category", "duration", "plays", "url", "dmca", "explicit"]
UNITS = {"s": 1.0, "ms": 0.001}
TRUE, FALSE = {"true", "1", "1.0", "yes"}, {"false", "0", "0.0", "no", ""}


def load_table(path, columns=None):
    """Read JSON lines. Nested fields get dotted names, such as stats.playedCount.

    Uploader details are never loaded. With columns given, only those are kept.
    """
    def pick(record, dotted):
        for key in dotted.split("."):
            if key not in record:
                raise ValueError(f"Column not in metadata: {dotted}")
            record = record[key]
        return record

    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            record.pop("owner", None)
            rows.append({c: pick(record, c) for c in columns} if columns else record)
    return pd.DataFrame(rows) if columns else pd.json_normalize(rows)


def load_schema(path):
    schema = json.loads(Path(path).read_text())
    missing = [k for k in FIELDS + ["duration_unit", "sfx_value"] if not schema.get(k)]
    if missing:
        raise ValueError(f"Fill in {path} after running inspect. Unset: {missing}")
    if schema["duration_unit"] not in UNITS:
        raise ValueError(f"duration_unit must be one of {list(UNITS)}")
    return schema


def parse_flag(value):
    """True/False for a flag. Null means 'not flagged' (counted separately)."""
    if value is None or value is pd.NA or (isinstance(value, float) and pd.isna(value)):
        return False
    text = str(value).strip().lower()
    if text in TRUE:
        return True
    if text in FALSE:
        return False
    raise ValueError(f"Unrecognised flag value: {value!r}")


def normalise(df, schema):
    absent = [schema[f] for f in FIELDS if schema[f] not in df.columns]
    if absent:
        raise ValueError(f"Columns not in metadata: {absent}. Have: {list(df.columns)}")
    out = pd.DataFrame({f: df[schema[f]] for f in FIELDS}).reset_index(drop=True)
    out["null_flags"] = out[["dmca", "explicit"]].isna().any(axis=1)
    for flag in ("dmca", "explicit"):
        out[flag] = out[flag].map(parse_flag).astype(bool)
    out["seconds"] = pd.to_numeric(out.pop("duration")) * UNITS[schema["duration_unit"]]
    out["plays"] = pd.to_numeric(out["plays"])
    out["title"] = out["title"].fillna("").astype(str)
    out["category"] = out["category"].fillna("").astype(str).str.strip().str.lower()
    return out


def clip_id(url):
    """Filename-safe id that does not depend on the dataset's own ids."""
    return hashlib.sha1(url.encode()).hexdigest()[:12]


def filter_and_rank(df, sfx_value="sfx"):
    """Return (ranked candidates, list of (rule, rows left))."""
    log = [("all rows", len(df))]

    def keep(mask, rule):
        nonlocal df
        df = df[mask]
        log.append((rule, len(df)))

    keep(df["category"] == sfx_value.lower(), f"category is {sfx_value}")
    keep(~df["dmca"], "not flagged dmca")
    keep(~df["explicit"], "not flagged explicit")
    keep(df["seconds"].notna() & (df["seconds"] > 0), "has a length")
    keep(df["seconds"] < MAX_SECONDS, f"under {MAX_SECONDS:g} s")
    keep(df["plays"].notna(), "has a play count")
    keep(df["url"].fillna("").astype(str).str.match(r"https?://"), "has a web link")
    # Same link listed twice is one clip, not two versions of an effect.
    df = df.sort_values(["plays", "url"], ascending=[False, True], kind="stable")
    keep(~df["url"].duplicated(), "one row per link")
    df = df.reset_index(drop=True)
    df.insert(0, "rank", df.index + 1)
    df.insert(1, "clip_id", df["url"].map(clip_id))
    return df, log
