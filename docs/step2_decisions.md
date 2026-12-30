# Step 2: decisions and assumptions

First question: how many English TikTok clips does eMotions have? This decides whether 60 clips is realistic.

Status: audio extraction and language check in progress.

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

## Known limits

- The recogniser can count sung lyrics as speech. A song's words are not what the creator is saying, so these need checking.
- The range we report covers sampling error only, not mistakes by the recogniser.
- Several clips can come from one creator. The final sample should limit clips per creator.
