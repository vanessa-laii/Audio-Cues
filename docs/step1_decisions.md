# Step 1: decisions and assumptions

Goal: from MemeEffect-382K, make a list of about 15 named sound effects, keeping every version of each.

Status: 50 clips selected on 2026-12-29 and labelled by one listener. Result: 28 named effects from 48 clips, in `results/step1_effects.csv`. A few names still need a second listen (see below).

## How to run

```
python -m step1.inspect_metadata data/raw/<file>                   # then fill in step1/schema.json
python -m step1.select_clips data/raw/<file> --revision <commit>   # 50 working clips
python -m step1.listening_page                                     # data/step1/listen.html
python -m step1.finalize data/step1/labels.csv                     # named effects
```

## Decisions

| # | Decision | Why |
|---|---|---|
| 1 | Column names live in `step1/schema.json`, filled in from real rows. | The code stops on a wrong name instead of guessing. |
| 2 | "Under five seconds" is checked in the metadata and again on the decoded audio. | Listed lengths can be wrong. |
| 3 | Rows with no length or play count are dropped and counted. | They cannot be filtered or ranked. |
| 4 | "Explicit" means the `explicit` flag. The separate `moderationStatus` field is not used. | The plan names the flag. The two disagree on many rows, but none of our 50 is marked explicit in either. |
| 5 | A link works if it downloads, decodes, is not silent and is under five seconds. | A page can load and still hold no usable sound. |
| 6 | Temporary failures and refusals (401, 403) are "unresolved", not dead. No clip list is written while any remain. Retry on another day, then accept them with `--accept-unresolved` and report the number. | Skipping one swaps in a less popular clip. |
| 7 | The same link listed twice is one clip. The same sound at two links stays as two versions. | The plan keeps every version. |
| 8 | The computer suggests groups. A person listens and decides. | Titles are unreliable, and the similarity score is only a hint. |
| 9 | **Changed after labelling.** The page asked for one name per recording. The listener's names group by type of sound instead, so we kept the names and numbered the separate recordings inside each one. | This matches the plan's example, "deep boom", and gives Step 2 more versions. The risk is that pooling different recordings blurs a pattern, so Step 3 should check whether recordings of one effect behave alike. |
| 9a | Two clips under one name count as the same recording if their waveforms align at 0.8 or higher. | Set after seeing the data. Clips with different names never scored above 0.35. Exact copies scored 0.999 or higher, and three gunshots that look like edits of one source scored 0.82 to 0.83. |
| 10 | Laughs and screams without words are effects. Short stings such as a rimshot are effects. Any clear words make a clip speech. | The plan's definition leaves these open. |
| 11 | "Unsure" clips are left out of the final list. | A doubtful template would cause false matches in Step 2. |
| 12 | Titles are hidden until opened on the listening page. | They could sway the listener. |
| 13 | The dataset version, file fingerprint, run date and column mapping are saved in `summary.json`. | Links and play counts change over time. |
| 14 | Only names and counts go in `results/`. Audio, titles and links stay in `data/`, which git ignores. | The license is non-commercial with no derivatives. |

## What the data showed

Dataset version `adc132ca3472a5b2088bfa8ec1d1cd6baeae1488`. The file matches the fingerprint published by Hugging Face.

| Rule | Rows left |
|---|---|
| All rows | 382,796 |
| Category is `sfx` | 27,378 |
| Not flagged `dmca` | 27,378 |
| Not flagged explicit | 25,071 |
| Has a length | 25,070 |
| Under five seconds | 13,441 |
| One row per link | 8,808 |
| Most played with working links | 50 (50 links tried, 50 worked) |

1. **The dataset is smaller than its name.** 130,205 rows are exact repeats, leaving 252,591 unique clips. Cite that number.
2. **The `dmca` filter removes nothing.** The flag is false on every row, so it is no evidence that a sound is free of claims.
3. **Few versions per effect.** The 28 effects hold 48 clips and about 42 separate recordings. Only 9 effects have more than one recording.
4. **Popular effects are often filed under `memes`.** Among unique short clips, 156 `memes` clips have more plays than the 50th `sfx` clip. Without the category rule, the top 50 would hold 32 `memes` and 12 `sfx` clips.
5. **Audio is available in bulk.** `sleeping-ai/MemeEffect-382K-audio` holds the audio (about 118 GB). The plan lists audio as missing. We used the original links and did not need it.

## Decided: `sfx` only

We use only clips from the `sfx` category and do not search other categories for more copies.

- **Why:** it follows the plan, and needs no further labelling.
- **Cost:** most effects have one recording, so Step 2 will miss videos that use a different copy. Report this as a limit.
- **`dmca`:** the filter is applied, but the flag is false on every row, so it does not show that a sound is free of claims.

## If we do not get about 15

Set before seeing any data, so the list is not tuned to a number.

- Fewer than 10 effects: rerun with `--target 100` and label the new clips. Saved answers are kept.
- More than 20: keep them all. Never merge different sounds to reach 15.

We got 28, so all are kept.

## Names that need a second listen

The labels stand as they are. Recheck one of these only if Step 2 picks it as one of the three effects.

- **electric sound** covers three sounds that differ a lot, including a wrong-answer buzzer and a glitch.
- **boing** covers two sounds that differ a lot.
- **screaming** includes a clip whose title contains words. If words are audible, the rules make it speech.
- One clip is marked music with the note "not a [music]". It is left out for now, like music.
- **beep** recordings are uncertain: plain tones of the same pitch align even when made separately.

## Assumptions and limits

- Play count reflects how popular a sound is on soundboards, and may favor older uploads. It may not reflect how often creators edit it into videos.
- Only links that work today can be chosen.
- Titles suggest some of the 50 are scene sounds in ordinary use, such as knocking and gunshots. Step 2 must confirm that each use was edited in.
- "Every version" means every version within the clips we collect, not in all of MemeEffect.
- The 0.8 similarity cut-off is not calibrated. It only affects page order. Do not reuse it in Step 2.
- One listener is enough for the pilot. A second person should check the versions of the three effects chosen in Step 2, in a private browser window so the first answers are hidden.

## For Step 2

Effects with more versions get more chances to match, which could favor them when choosing the top three. Search once per recording, and measure false matches for each effect.

## Review before running

Two independent reviews were done before the code was run, one for bugs and one against the plan. Main fixes:

- a busy proxy no longer stops the run
- temporary failures no longer change the sample
- interrupted downloads are not reused
- decoding is limited in size
- the playlist safety test now fails if the protection is removed
- saved answers survive a longer list
- listening rules and dataset version were added

A third review checked the final code before the real run and found nothing blocking.
