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

Search all 7,337 clips for the effects first, then check language only on the clips with a match. This avoids transcribing thousands of clips that will not be used.

## Known limits

- The recogniser can count sung lyrics as speech. A song's words are not what the creator is saying, so every chosen clip needs its transcript read.
- The range we report covers sampling error only, not mistakes by the recogniser.
- Several clips can come from one creator. The final sample should limit clips per creator.
