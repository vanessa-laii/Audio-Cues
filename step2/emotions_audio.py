"""Get the audio of the TikTok clips in eMotions, one 1 GB file at a time.

    python -m step2.emotions_audio

eMotions has no platform column. Clips numbered 25000-39999 are the TikTok ones:
there are exactly 7,337, the paper's TikTok count. See docs/step2_decisions.md.

Writes data/emotions/clips.csv and data/emotions/audio/<id>.flac (16 kHz mono).
A clip with no usable audio gets <id>.none holding the reason. Safe to rerun:
finished clips are skipped and each video file is deleted after use.
"""
import argparse
import json
import os
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import requests

REPO = "https://huggingface.co/datasets/Conna/eMotions/resolve/"
REVISION = "bb97b7453720968aa6793bd962a8880a459acadc"
TREE = f"https://huggingface.co/api/datasets/Conna/eMotions/tree/{REVISION}?recursive=true"
FIRST, LAST, EXPECTED = 25000, 39999, 7337
COLUMNS = ["file_name", "emotion_category", "duration_sec"]


class RangeFile:
    """Read parts of a remote file, so a table's small columns cost almost nothing."""

    closed = False

    def __init__(self, url, session):
        self.url, self.session, self.pos = url, session, 0
        r = session.head(url, allow_redirects=True, timeout=30)
        r.raise_for_status()
        self.size = int(r.headers["content-length"])

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: 0, 1: self.pos, 2: self.size}[whence] + offset
        return self.pos

    def read(self, n=-1):
        end = self.size if n is None or n < 0 else min(self.size, self.pos + n)
        if end <= self.pos:
            return b""
        r = self.session.get(self.url, headers={"Range": f"bytes={self.pos}-{end - 1}"}, timeout=60)
        r.raise_for_status()
        if r.status_code != 206 or len(r.content) != end - self.pos:
            raise OSError("server did not return the requested range")
        self.pos = end
        return r.content

    def close(self):
        self.closed = True


def is_tiktok(file_name):
    return FIRST <= int(Path(file_name).stem) <= LAST


def has_result(audio_dir, clip):
    return any((audio_dir / f"{clip}.{end}").exists() for end in ("flac", "none"))


def list_clips():
    tree = requests.get(TREE, timeout=60)
    tree.raise_for_status()
    paths = sorted(f["path"] for f in tree.json() if f["path"].endswith(".parquet"))

    def rows(path):
        for attempt in range(4):
            try:
                f = RangeFile(REPO + REVISION + "/" + path, requests.Session())
                return pq.read_table(f, columns=COLUMNS).to_pandas().assign(source=path)
            except OSError:  # includes every requests error
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)

    with ThreadPoolExecutor(8) as pool:
        clips = pd.concat(pool.map(rows, paths), ignore_index=True)
    clips = clips[clips["file_name"].map(is_tiktok)].sort_values("file_name").reset_index(drop=True)
    clips.insert(0, "clip", clips["file_name"].map(lambda f: Path(f).stem))
    if len(clips) != EXPECTED or clips["clip"].duplicated().any():
        raise ValueError(f"Expected {EXPECTED} distinct TikTok clips, found {len(clips)}")
    return clips


def extract(video, out):
    """Write out (a .flac) or a .none file with the reason. A timeout writes neither."""
    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        f.write(video)
        f.flush()
        part = out.with_suffix(".part")
        try:
            p = subprocess.run(
                ["ffmpeg", "-v", "error", "-nostdin", "-y", "-protocol_whitelist", "file",
                 "-format_whitelist", "mov", "-i", f.name, "-map", "0:a:0", "-t", "600",
                 "-ac", "1", "-ar", "16000", "-f", "flac", str(part)],
                capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired:
            part.unlink(missing_ok=True)
            return
    if p.returncode:
        part.unlink(missing_ok=True)
        out.with_suffix(".none").write_text((p.stderr.strip().splitlines() or ["ffmpeg failed"])[0][:200])
    else:
        part.replace(out)


def process_file(path, clips, audio_dir, work_dir):
    """Download one parquet file, extract the wanted audio, delete the file."""
    todo = {c for c in clips["clip"] if not has_result(audio_dir, c)}
    if not todo:
        return
    local = work_dir / Path(path).name
    try:
        subprocess.run(["curl", "-sSL", "--fail", "--retry", "3", "--retry-all-errors",
                        "--speed-limit", "10000", "--speed-time", "60", "-o", str(local),
                        REPO + REVISION + "/" + path], check=True)
        table = pq.read_table(local, columns=["file_name", "video_data"])
        names = [Path(n).stem for n in table["file_name"].to_pylist()]
        videos = table["video_data"].combine_chunks()
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            list(pool.map(lambda i: extract(videos[i].as_buffer(), audio_dir / f"{names[i]}.flac"),
                          [i for i, n in enumerate(names) if n in todo]))
    finally:
        local.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/emotions")
    out = Path(p.parse_args().out)
    audio_dir, work_dir = out / "audio", out / "work"
    audio_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(exist_ok=True)

    clips = list_clips()
    clips.to_csv(out / "clips.csv", index=False)
    for path, group in clips.groupby("source"):
        process_file(path, group, audio_dir, work_dir)
        print(path, len(group), "clips", flush=True)
    done = sum((audio_dir / f"{c}.flac").exists() for c in clips["clip"])
    unfinished = [c for c in clips["clip"] if not has_result(audio_dir, c)]
    (out / "audio_summary.json").write_text(json.dumps(
        {"revision": REVISION, "tiktok_clips": len(clips), "with_audio": done,
         "without_audio": len(clips) - done - len(unfinished), "unfinished": unfinished}, indent=2))
    print(f"{done} of {len(clips)} clips have audio")
    if unfinished:
        raise SystemExit(f"{len(unfinished)} clips unfinished. Rerun.")


if __name__ == "__main__":
    main()
