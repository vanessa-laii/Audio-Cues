"""Synthetic data only. Nothing is downloaded."""
import subprocess

import numpy as np
import pandas as pd
import pytest
from scipy.io import wavfile

from step2 import emotions_audio as ea
from step2 import english


def make_video(path, sound=True):
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=s=64x64:d=1"]
    cmd += ["-f", "lavfi", "-i", "sine=d=1"] if sound else []
    subprocess.run([*cmd, "-shortest", str(path)], check=True)
    return path.read_bytes()


def test_only_the_tiktok_block_is_kept():
    assert [ea.is_tiktok(f"{n:08d}.mp4") for n in (24999, 25000, 32600, 39999, 40000)] == [False, True, True, True, False]


def test_extract(tmp_path, monkeypatch):
    ea.extract(make_video(tmp_path / "v.mp4"), tmp_path / "a.flac")
    ea.extract(make_video(tmp_path / "w.mp4", sound=False), tmp_path / "b.flac")
    assert (tmp_path / "a.flac").exists() and not (tmp_path / "b.flac").exists()
    assert "no streams" in (tmp_path / "b.none").read_text()

    def slow(cmd, **kw):
        (tmp_path / "c.part").touch()
        raise subprocess.TimeoutExpired(cmd, 1)

    monkeypatch.setattr(ea.subprocess, "run", slow)
    ea.extract(b"x", tmp_path / "c.flac")
    assert not ea.has_result(tmp_path, "c") and not list(tmp_path.glob("*.part"))


def test_process_file_takes_wanted_clips_cleans_up_and_does_not_repeat(tmp_path, monkeypatch):
    video, mute = make_video(tmp_path / "v.mp4"), make_video(tmp_path / "w.mp4", sound=False)
    source = tmp_path / "source.parquet"
    pd.DataFrame({"file_name": ["00025000.mp4", "00025001.mp4", "00000001.mp4"],
                  "video_data": [video, mute, video]}).to_parquet(source)
    real = subprocess.run

    def fake(cmd, **kw):
        if cmd[0] == "curl":
            return real(["cp", str(source), cmd[cmd.index("-o") + 1]], check=True)
        return real(cmd, **kw)

    monkeypatch.setattr(ea.subprocess, "run", fake)
    audio, work = tmp_path / "audio", tmp_path / "work"
    audio.mkdir(), work.mkdir()
    clips = pd.DataFrame({"clip": ["00025000", "00025001"]})
    ea.process_file("data/x.parquet", clips, audio, work)
    assert sorted(f.name for f in audio.iterdir()) == ["00025000.flac", "00025001.none"]
    assert not list(work.iterdir())
    monkeypatch.setattr(ea.subprocess, "run", lambda *a, **k: pytest.fail("should not download again"))
    ea.process_file("data/x.parquet", clips, audio, work)


def test_range_file_reads_a_real_table(tmp_path):
    pd.DataFrame({"a": range(500), "big": ["x" * 50] * 500}).to_parquet(tmp_path / "t.parquet")
    data = (tmp_path / "t.parquet").read_bytes()

    class Reply:
        def __init__(self, body, status):
            self.content, self.status_code, self.headers = body, status, {"content-length": str(len(data))}

        def raise_for_status(self):
            pass

    class Session:
        def head(self, *a, **k):
            return Reply(b"", 200)

        def get(self, url, headers, timeout):
            a, b = map(int, headers["Range"][6:].split("-"))
            return Reply(data[a:b + 1], 206)

    table = ea.pq.read_table(ea.RangeFile("u", Session()), columns=["a"])
    assert table["a"].to_pylist() == list(range(500))


def test_english_refuses_incomplete_audio_and_missing_model(tmp_path, monkeypatch):
    (tmp_path / "audio").mkdir()
    pd.DataFrame({"clip": ["00025000"]}).to_csv(tmp_path / "clips.csv", index=False)
    monkeypatch.setattr("sys.argv", ["x", "--model", str(tmp_path), "--dir", str(tmp_path)])
    with pytest.raises(SystemExit, match="No model"):
        english.main()
    (tmp_path / "model.bin").touch()
    with pytest.raises(SystemExit, match="not complete"):
        english.main()


def test_decode(tmp_path):
    wavfile.write(tmp_path / "a.wav", 8000, np.zeros(8000, np.int16))
    assert len(english.decode(tmp_path / "a.wav")) == 16000


def test_word_count_and_rule():
    assert english.count_words("Don't stop, it's 3 o'clock!") == 5
    row = dict(language="en", probability=0.8, words=10)
    assert english.is_english(row)
    for change in (dict(language="de"), dict(probability=0.79), dict(words=9)):
        assert not english.is_english({**row, **change})


def test_wilson_and_summary():
    low, high = english.wilson(50, 100)
    assert (round(low, 3), round(high, 3)) == (0.404, 0.596)
    rows = pd.DataFrame([dict(language="en", probability=0.85, words=20), dict(language="en", probability=0.99, words=3),
                         dict(language="es", probability=0.99, words=0), dict(language="none", probability=0.0, words=0)])
    s = english.summarise(rows, 1000)
    assert (s["english"], s["estimated_english_clips"]) == (1, 250)
    assert s["english_at_other_cutoffs"] == {"0.5": 1, "0.9": 0, "0.95": 0}
