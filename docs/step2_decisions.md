# Step 2: decisions and assumptions

First question: how many English TikTok clips does eMotions have? This decides whether 60 clips is realistic.

Status: done on 2026-12-30. eMotions has roughly 1,400 TikTok clips in spoken English.

## How to run

```
python -m step2.emotions_audio                          # audio of the TikTok clips, about 38 GB passes through
python -m step2.english --model data/models/<folder>    # language check on 500 random clips
```

## Decisions

| # | Decision | Why |
|---|---|---|
| 1 | TikTok clips only. | Chosen by the authors. |
| 2 | TikTok means clips numbered 25000 to 39999. | eMotions has no platform column. This block holds exactly 7,337 clips, the paper's TikTok count. In the files we opened, TikTok-style video IDs appear almost only here, and no Douyin or Kuaishou tags do. |
| 3 | The 8 clips numbered above 64000 are left out. | At least one looks like TikTok, but the block above already matches the paper's count. |
| 4 | English means the speech recogniser says English with probability 0.8 or higher, and hears at least 10 words. | The plan sets 10 words. The probability is our choice, and the counts at other cut-offs are reported. |
| 5 | Parts without speech are cut out before the language is detected. | Recognisers invent words over music. |
| 6 | Audio, transcripts and clip numbers stay in `data/`. Only counts go in `results/`. | The paper allows academic use only, with no passing on. |

## Result

All 7,337 TikTok clips had audio. In a random sample of 500:

| | Clips | Share | Estimate for all TikTok clips (95% range) |
|---|---|---|---|
| Pass the English rule | 116 | 23% | 1,702 (1,446 to 1,988) |
| Of those, spoken and not song lyrics | 96 | 19% | 1,409 (1,173 to 1,679) |
| Of those, at least 10 seconds long | 88 | 18% | about 1,290 |

- 169 of the 500 clips had no speech at all.
- "Not song lyrics" comes from reading the transcripts, not from listening. We removed 20 clear cases. A few unclear ones stayed in.
- The last row matters because the plan needs five seconds on each side of an effect.

**What it means.** To reach 20 uses, the rarest of the three effects must appear in about 1.5% of these clips, even if the detector misses nothing. eMotions alone may or may not be enough. The next step answers this by searching for the effects.

**Topics come in blocks.** Neighboring clip numbers often share a topic, such as skateboarding, weddings or baseball. An effect could look distinctive only because one topic uses it, so the final sample should spread across topics as well as creators.

## Next

All 7,337 clips were searched first, then language was checked only on the clips with a match. The result is under "Search result" below.

## Known limits

- The recogniser can count sung lyrics as speech. A song's words are not what the creator is saying, so every chosen clip needs its transcript read.
- The range we report covers sampling error only, not mistakes by the recogniser.
- Several clips can come from one creator. The final sample should limit clips per creator.

# Detector

Status: tested, and all 7,337 TikTok clips searched, on 2026-12-30.

```
python -m step2.planted_test    # hidden-effect test
python -m step2.search          # about 2 hours, safe to rerun
```

## How it works

Each effect file is slid along a clip and compared at every moment. The clip's background is evened out first, so speech and music hide less. Exact duplicate files are searched once, which leaves 47 files.

## Decisions

| # | Decision | Why |
|---|---|---|
| 7 | Match waveforms directly. PANNs is not used yet. | The plan makes direct matching the main method and PANNs a backup. |
| 8 | Set each effect's cut-off with decoys: the effect played backwards, and pitched up 12%. | Neither should occur in real clips, so they show how high a false match can score. |
| 9 | A decoy that still matches its own effect is dropped. | A plain tone sounds the same backwards. |
| 10 | In the search, a decoy score counts only in clips where it beats the effect. | Otherwise a real use could raise its own cut-off. |
| 11 | "Notification sound" is not searched. | It lasts 0.1 s and no decoy works for it, so there is no fair cut-off. |

## Hidden-effect test

Each effect was added to random TikTok clips at a random moment, compressed at 64 kbps, and counted as found if it scored above the cut-off at the right time. There were 460 tries per row. Cut-offs came from 1,000 other clips.

| Hidden effect | Found | Found, without beeps |
|---|---|---|
| Quiet (10 dB below the clip) | 77% | 84% |
| As loud as the clip | 90% | 95% |
| Loud (10 dB above) | 97% | 99.8% |
| As loud, cut to 60% of its length | 83% | 90% |
| As loud, 2% faster | 2% | 2% |
| As loud, 6% faster | 1% | 1% |

Results for each effect are in `results/step2_detector_test.csv`.

## Search result

**eMotions TikTok clips do not contain these effects often enough for the pilot.** Only 59 of 7,337 clips match any of the 27 effects searched. The plan needs about 20 usable clips for each of three effects.

| Effect | Clips matched | Expected false | In English | In English, with 5 s on each side |
|---|---|---|---|---|
| beep | 34 | 3 | 20 | 13 |
| ding | 10 | 0.5 | 6 | 3 |
| fart | 5 | 0.5 | 2 | 2 |
| whip | 3 | 1.5 | 0 | 0 |
| cash register | 2 | 0.5 | 2 | 2 |
| cricket | 1 | 0.5 | 1 | 0 |

Kiss, slap and "meow meow aggressive" matched 2 clips each, and click, quack, exaggerated crying and metal banging matched 1 each. None of those are in English. The other 14 effects matched nothing. Counts for every effect are in `results/step2_matches.csv`.

- **No match has been confirmed by ear yet.** The English counts are a one-off check that applies the rule in `step2/english.py` to the 59 clips. Their transcripts were not checked for song lyrics.
- **The cut-offs are not hiding many uses.** Just below them, decoys score as often as the effects do, so lowering them would mostly add false matches. With beeps left out, the final cut-offs still find 91% of hidden effects at equal loudness and 75% of quiet ones.
- **Edited copies could be hiding.** The search misses copies whose speed was changed, and other recordings of the same kind of sound. It shows that these exact files are rare, not that such sounds are rare.
- **Beep is a poor replacement.** Many of its matches look like censored swearing in the transcripts. A tone that covers a swear word follows from the words themselves, so its pattern would be circular.
- **Popularity on the soundboard did not predict use here.** The 50 most-copied sounds were a guess at what creators use, and the guess was mostly wrong for these clips.

## Limits

- **Sped-up or slowed-down copies are missed.** So are different recordings of the same kind of sound.
- **Beeps are unreliable.** Any plain tone looks alike, so beep should not be one of the three effects.
- **Boing, boom, fart, knocking and pop are weaker.** At least one recording of each was found 60 to 70% of the time at equal loudness.
- **Each effect had only 10 tries per file and condition,** so results for a single effect are rough.
- **The test hides our own files.** Real copies may be edited in ways we did not try, so real recall is probably lower.
- **Knocks, slaps and gunshots can happen in the scene itself.** Every chosen clip still needs a listen.
