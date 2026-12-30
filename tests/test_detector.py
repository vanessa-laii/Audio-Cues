"""Synthetic audio only."""
import numpy as np
import pandas as pd
import pytest

from step2 import detector, planted_test, search

SR = detector.SR


def noise(seconds, seed, scale=0.1):
    return (np.random.default_rng(seed).normal(size=int(seconds * SR)) * scale).astype(np.float32)


def effect(seed=1, seconds=0.5):
    x = noise(seconds, seed, 0.3)
    return x * np.exp(-6 * np.arange(len(x)) / SR).astype(np.float32)


def test_exact_copy_scores_one_at_the_right_place():
    clip = noise(5, 0, 1e-5)
    clip[30000:38000] += effect()
    s = detector.Matcher([effect()]).scores(clip)[0]
    assert len(s) == len(clip) - 8000 + 1
    assert s.argmax() == 30000 and s.max() > 0.95 and s.max() <= 1.01


def test_found_under_louder_background_but_not_backwards_or_absent():
    clip = noise(20, 0)
    e = effect()
    clip[100000:108000] += e * 0.1 / planted_test.rms(e) * 0.5  # 6 dB below the background
    here, backwards, other = detector.Matcher([e, e[::-1], effect(seed=9)]).scores(clip)
    assert here.argmax() == 100000 and here.max() > 2 * max(backwards.max(), other.max())


@pytest.mark.parametrize("at", [0, 440000, 520000, 700000, 80 * SR - 8000])
def test_no_blind_spots_in_a_long_clip(at):
    clip = noise(80, 0, 0.05)
    clip[at:at + 8000] += effect()
    s = detector.Matcher([effect(), effect(2, 4.5)]).scores(clip)[0]
    assert s.argmax() == at and s.max() > 0.7


def test_short_pop_cannot_beat_a_perfect_match():
    t = np.arange(int(0.12 * SR)) / SR
    pop = (np.sin(2 * np.pi * 300 * t) * np.exp(-40 * t)).astype(np.float32)
    clip = noise(5, 0, 1e-4)
    clip[30000:30000 + len(pop)] += pop
    here, backwards = detector.Matcher([pop, pop[::-1]]).scores(clip)
    assert abs(int(here.argmax()) - 30000) <= 1 and 0.85 < here.max() <= 1.01
    assert backwards.max() < here.max()


def test_start_between_two_samples_is_still_found():
    e, size = effect(), 8064
    late = np.fft.irfft(np.fft.rfft(e, size) * np.exp(-1j * np.pi * np.fft.rfftfreq(size)), size)
    clip = noise(5, 0, 1e-5)
    clip[30000:30000 + size] += late.astype(np.float32)
    assert detector.Matcher([e]).scores(clip)[0].max() > 0.9


def test_a_tone_does_not_use_its_backwards_copy_as_a_decoy():
    tone = np.sin(2 * np.pi * 1000 * np.arange(8000) / SR).astype(np.float32)
    assert len(detector.decoys(tone)) == 1 and len(detector.decoys(effect())) == 2


def test_silence_and_clip_shorter_than_effect():
    m = detector.Matcher([effect()])
    assert m.scores(np.zeros(SR))[0].max() == 0
    assert len(m.scores(noise(0.1, 0))[0]) == 0


def test_peaks_are_separated():
    s = np.zeros(50000)
    s[[1000, 1500, 30000]] = [0.9, 0.8, 0.7]
    assert detector.peaks(s, 0.5) == [(1000, 0.9), (30000, 0.7)]


def test_plant_level_and_place():
    clip, e = noise(5, 0), effect()
    mix, at = planted_test.plant(clip, e, -10, 1.0, 1.0, np.random.default_rng(0))
    size = len(e) + 64
    added = mix[at:at + size] - clip[at:at + size]
    level = 20 * np.log10(planted_test.rms(added) / planted_test.rms(clip[at:at + size]))
    assert abs(level + 10) < 0.1 and np.array_equal(mix[:at], clip[:at])


def test_compression_keeps_time():
    clip = noise(5, 0, 1e-4)
    clip[30000:38000] += effect()
    s = detector.Matcher([effect()]).scores(planted_test.compress(clip))[0]
    assert abs(int(s.argmax()) - 30000) <= 2


def test_collect_uses_competing_decoys_and_merges_copies():
    e = dict(recording=1, seconds_long=0.2, decoys=2)
    effects = [dict(key="a", effect="ding", **e), dict(key="b", effect="ding", **e),
               dict(key="c", effect="boom", **e), dict(key="d", effect="tone", **{**e, "decoys": 0})]
    rows = [dict(clip="1", found=[["a", 3.0, 0.8], ["b", 3.1, 0.6], ["a", 9.0, 0.5], ["c", 3.0, 0.29]],
                 best=dict(a=0.8, b=0.6, c=0.29, d=0.9), decoy=dict(a=0.7, b=0.3, c=0.1, d=0)),
            dict(clip="2", found=[], best=dict(a=0.1, b=0.1, c=0.1, d=0.9), decoy=dict(a=0.2, b=0.3, c=0.3, d=0))]
    matches, cutoffs = search.collect(rows, effects)
    # In clip 1 the real ding beats its decoy (0.7), so that decoy score must not set the cut-off.
    assert cutoffs["cutoff"].tolist() == [0.2, 0.3, 0.3] and "d" not in set(cutoffs["key"])
    assert sorted(zip(matches["effect"], matches["seconds"])) == [("ding", 3.0), ("ding", 9.0)]
    empty, _ = search.collect(rows[1:], effects)
    assert len(empty) == 0


def test_peaks_limit():
    assert len(detector.peaks(np.ones(200000), 0.5, limit=3)) == 3


def test_effect_without_a_decoy_is_not_reported_as_found():
    rows = pd.DataFrame([dict(key="a", effect="ding", recording=1, condition="equal", score=0.5),
                         dict(key="a", effect="ding", recording=1, condition="equal", score=0.1),
                         dict(key="b", effect="blip", recording=1, condition="equal", score=0.5)])
    table, overall = planted_test.report(rows, pd.DataFrame(dict(key=["a", "b"], decoys=[2, 0], cutoff=[0.3, 0.0])))
    assert overall["equal"] == 0.5 and [i[0] for i in table.index] == ["ding"]
