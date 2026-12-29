"""All audio here is synthetic. Nothing is downloaded."""
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests
from scipy.io import wavfile

from step1 import audio, finalize, listening_page, metadata, select_clips

SCHEMA = dict(title="t", category="c", duration="d", duration_unit="s", plays="p",
              url="u", dmca="m", explicit="e", sfx_value="sfx")


def row(**kw):
    return {**dict(t="x", c="sfx", d=1.0, p=10, u="https://h/a", m=False, e=False), **kw}


def rank(rows, **schema):
    s = {**SCHEMA, **schema}
    return metadata.filter_and_rank(metadata.normalise(pd.DataFrame(rows), s))


def tone(f=440, seconds=1.0, decay=4.0):
    t = np.arange(int(seconds * audio.SR)) / audio.SR
    return (np.sin(2 * np.pi * f * t) * np.exp(-decay * t) * 0.5).astype(np.float32)


def noise(seconds=1.0, seed=0):
    t = np.arange(int(seconds * audio.SR)) / audio.SR
    return (np.random.default_rng(seed).normal(size=len(t)) * np.exp(-3 * t) * 0.2).astype(np.float32)


def test_filters_and_order():
    ranked, log = rank([
        row(u="https://h/low", p=1), row(u="https://h/high", p=99),
        row(u="https://h/music", c="music"), row(u="https://h/dmca", m=True),
        row(u="https://h/exp", e="true"), row(u="https://h/five", d=5.0),
        row(u="https://h/null", d=None), row(u="https://h/high", p=50), row(u=None),
    ])
    assert ranked["url"].tolist() == ["https://h/high", "https://h/low"]
    assert ranked["rank"].tolist() == [1, 2]
    assert ranked["plays"].tolist() == [99, 1]
    assert log[0] == ("all rows", 9) and log[-1][1] == 2


def test_milliseconds():
    ranked, _ = rank([row(d=4999), row(u="https://h/b", d=5000)], duration_unit="ms")
    assert ranked["url"].tolist() == ["https://h/a"]


def test_unknown_flag_and_missing_column_raise():
    with pytest.raises(ValueError, match="flag"):
        rank([row(m="maybe")])
    with pytest.raises(ValueError, match="Columns"):
        rank([row()], plays="nope")


def test_nested_fields_load_without_uploader(tmp_path):
    f = tmp_path / "m.jsonl"
    f.write_text(json.dumps({"path": "u", "stats": {"playedCount": 3}, "owner": {"name": "someone"}}) + "\n")
    assert metadata.load_table(f, ["path", "stats.playedCount"]).to_dict("records") == [
        {"path": "u", "stats.playedCount": 3}]
    assert not [c for c in metadata.load_table(f).columns if "owner" in c]
    with pytest.raises(ValueError, match="stats.nope"):
        metadata.load_table(f, ["stats.nope"])


def test_unfilled_schema_raises(tmp_path):
    f = tmp_path / "s.json"
    f.write_text(json.dumps({**SCHEMA, "plays": None}))
    with pytest.raises(ValueError, match="plays"):
        metadata.load_schema(f)


class FakeSession:
    def __init__(self, replies):
        self.replies = replies

    def get(self, url, **kw):
        reply = self.replies[url]
        if isinstance(reply, Exception):
            raise reply
        r = requests.Response()
        r.status_code, body = reply
        r.raw = io.BytesIO(body)
        return r


def wav_bytes(tmp_path, x):
    f = tmp_path / "x.wav"
    wavfile.write(f, audio.SR, x)
    return f.read_bytes()


def test_collect_skips_bad_links_and_stops_at_target(tmp_path, monkeypatch):
    monkeypatch.setattr(audio.time, "sleep", lambda s: None)
    names = ["gone", "busy", "junk", "long", "quiet", "ok1", "ok2", "ok3"]
    ranked, _ = rank([row(u=f"https://h/{n}", p=100 - i) for i, n in enumerate(names)])
    good = wav_bytes(tmp_path, tone())
    s = FakeSession({
        "https://h/gone": (404, b""), "https://h/busy": (503, b""), "https://h/junk": (200, b"<html>"),
        "https://h/long": (200, wav_bytes(tmp_path, tone(seconds=6))),
        "https://h/quiet": (200, wav_bytes(tmp_path, tone() * 0)),
        "https://h/ok1": (200, good), "https://h/ok2": (200, good),
    })
    clips, attempts = select_clips.collect(ranked, tmp_path / "a", s, 2)
    assert clips["url"].tolist() == ["https://h/ok1", "https://h/ok2"]
    assert attempts["status"].tolist() == ["dead", "unresolved", "dead", "dead", "dead", "ok", "ok"]


def test_our_own_network_block_is_not_a_dead_link(tmp_path):
    ranked, _ = rank([row()])
    s = FakeSession({"https://h/a": requests.exceptions.ProxyError("Tunnel connection failed: 403 Forbidden")})
    with pytest.raises(audio.Blocked):
        select_clips.collect(ranked, tmp_path / "a", s, 1)


def test_busy_proxy_is_retried_not_fatal(tmp_path, monkeypatch):
    monkeypatch.setattr(audio.time, "sleep", lambda s: None)
    ranked, _ = rank([row()])
    s = FakeSession({"https://h/a": requests.exceptions.ProxyError("Tunnel connection failed: 503 Busy")})
    _, attempts = select_clips.collect(ranked, tmp_path / "a", s, 1)
    assert attempts["status"].tolist() == ["unresolved"]


def test_refused_by_site_is_not_dead(tmp_path, monkeypatch):
    monkeypatch.setattr(audio.time, "sleep", lambda s: None)
    ranked, _ = rank([row()])
    _, attempts = select_clips.collect(ranked, tmp_path / "a", FakeSession({"https://h/a": (403, b"")}), 1)
    assert attempts["status"].tolist() == ["unresolved"]


def test_outage_stops_early(tmp_path, monkeypatch):
    monkeypatch.setattr(audio.time, "sleep", lambda s: None)
    ranked, _ = rank([row(u=f"https://h/{i}") for i in range(30)])
    s = FakeSession({f"https://h/{i}": (503, b"") for i in range(30)})
    _, attempts = select_clips.collect(ranked, tmp_path / "a", s, 1)
    assert len(attempts) == select_clips.MAX_FAILS_IN_A_ROW


def test_invalid_samples_are_dead():
    with pytest.raises(audio.Dead):
        audio.check(np.array([0.5, np.nan], dtype=np.float32), 5)


def run_select(tmp_path, monkeypatch, reply, *extra):
    monkeypatch.setattr(audio.time, "sleep", lambda s: None)
    pd.DataFrame([row(u="https://h/top", p=99), row()]).to_json(tmp_path / "m.jsonl", orient="records", lines=True)
    (tmp_path / "s.json").write_text(json.dumps(SCHEMA))
    s = FakeSession({"https://h/top": reply, "https://h/a": (200, wav_bytes(tmp_path, tone()))})
    s.headers = {}
    monkeypatch.setattr(select_clips.requests, "Session", lambda: s)
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path / "m.jsonl"), "--schema", str(tmp_path / "s.json"),
                                      "--out", str(tmp_path / "o"), "--target", "1", "--revision", "abc", *extra])
    select_clips.main()


def test_temporary_failure_withholds_the_list(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="temporarily"):
        run_select(tmp_path, monkeypatch, (503, b""))
    assert not (tmp_path / "o/clips.csv").exists() and (tmp_path / "o/attempts.csv").exists()
    run_select(tmp_path, monkeypatch, (503, b""), "--accept-unresolved")
    assert len(pd.read_csv(tmp_path / "o/clips.csv")) == 1
    assert json.loads((tmp_path / "o/summary.json").read_text())["dataset_revision"] == "abc"


def test_playlists_are_refused(tmp_path):
    wavfile.write(tmp_path / "s.wav", audio.SR, tone())
    f = tmp_path / "list"
    f.write_text("ffconcat version 1.0\nfile s.wav\n")
    # Control: plain ffmpeg does follow this file, so the refusal below means something.
    assert subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-f", "null", "-"]).returncode == 0
    with pytest.raises(audio.Dead):
        audio.decode(f)


def test_similarity_survives_copying_and_separates_sounds():
    x = tone()
    copy = np.concatenate([np.zeros(3000, np.float32), x * 0.3])
    copy = copy + np.random.default_rng(1).normal(size=len(copy)).astype(np.float32) * 1e-4
    same = audio.similarity(audio.log_mel(x), audio.log_mel(copy))
    other = audio.similarity(audio.log_mel(x), audio.log_mel(noise()))
    assert same > 0.8 > other


def test_groups_do_not_chain():
    sim = np.array([[1, .9, .1], [.9, 1, .9], [.1, .9, 1]])
    assert len(set(listening_page.group(sim))) == 2


def clips_and_labels():
    clips = pd.DataFrame({"clip_id": ["a", "b", "c"], "rank": [1, 2, 3], "pcm_sha1": ["1", "1", "2"]})
    labels = pd.DataFrame({"clip_id": ["a", "b", "c"], "kind": ["effect", "effect", "music"],
                           "effect": ["Ding", "ding ", ""], "notes": "", "listener": "L"})
    return clips, labels


def test_finalize_merges_names_and_keeps_versions():
    effects, table, kinds = finalize.build(*clips_and_labels(), {"a": tone(), "b": tone() * 0.3}.get)
    assert table.to_dict("records") == [dict(effect="ding", clips=2, recordings=1)]
    assert kinds == {"effect": 2, "music": 1}


@pytest.mark.parametrize("column,value", [("kind", ""), ("effect", ""), ("listener", ""), ("clip_id", "zz")])
def test_finalize_rejects_incomplete_labels(column, value):
    clips, labels = clips_and_labels()
    labels.loc[0, column] = value
    with pytest.raises(ValueError):
        finalize.build(clips, labels, lambda i: tone())


def test_recordings_are_split_inside_one_name():
    x = noise(seed=1)
    quiet_late_copy = np.concatenate([np.zeros(4000, np.float32), x * 0.2])
    assert finalize.number_recordings([x, noise(seed=2), quiet_late_copy]).tolist() == [1, 2, 1]
    assert finalize.number_recordings([x]).tolist() == [1]


def test_page_end_to_end(tmp_path):
    (tmp_path / "audio").mkdir()
    for name, x in {"aa": tone(), "bb": tone() * 0.5, "cc": noise()}.items():
        wavfile.write(tmp_path / "audio" / name, audio.SR, x)
    pd.DataFrame({"rank": [1, 2, 3], "clip_id": ["aa", "bb", "cc"], "title": ["<b>ding", "ding 2", "boom"],
                  "decoded_seconds": 1.0}).to_csv(tmp_path / "clips.csv", index=False)
    subprocess.run([sys.executable, "-m", "step1.listening_page", "--dir", str(tmp_path)], check=True,
                   cwd=Path(__file__).parents[1])
    page = (tmp_path / "listen.html").read_text()
    assert page.count("<audio") == 3 and page.count("data:audio/wav") == 3 and "&lt;b&gt;ding" in page
    g = pd.read_csv(tmp_path / "suggested_groups.csv").set_index("clip_id")["group"]
    assert g["aa"] == g["bb"] != g["cc"]
