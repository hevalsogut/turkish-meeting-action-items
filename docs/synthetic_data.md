# Synthetic training data: spec

Training data for the LoRA model: invented meeting transcripts with action-item labels in
MeetMind's format, written by a large open model, cross-checked by the same model and by code,
and partly checked by hand.

## What we produce

| File | Content |
|---|---|
| `data/train.jsonl` | 450 examples (100 of them human-checked) |
| `data/val.jsonl` | 50 examples, all from the human-checked set (35 tr, 10 en, 5 mixed) |
| `data/review/review.json` | 150 examples to check by hand (`review.md` = the same, readable) |
| `data/selected.jsonl`, `data/spares.jsonl` | the 500 picked by `select`, and passing extras used to replace dropped ones |
| `data/stats.json` | counts after `finalize` |

Records follow [LABELING.md](../LABELING.md) exactly (MeetMind's `eval/llm` format and rules);
the generation metadata is in `note` (`synthetic case=shared noisy=0 sector=lojistik ve kargo`).

### The mix (500 examples)

| | share | count |
|---|---:|---:|
| Turkish / English / mixed | 70 / 20 / 10 % | 350 / 100 / 50 |
| simple tasks | 20 % | 100 |
| rejected or unanswered proposal | 20 % | 100 |
| no tasks | 15 % | 75 |
| changed deadline or owner | 15 % | 75 |
| shared task | 15 % | 75 |
| unowned task | 15 % | 75 |
| Whisper-like noise | 20 % of every cell | 100 |

Language and case are crossed in exact quotas per cell (`synth/plan.py: quotas()`, e.g. 70 tr
simple, 15 en shared, 8 mixed unowned). Each conversation has 2–4 speakers and 3–12 lines and is
set in one of 45 sectors. Names come only from a fixed list of invented full names
(`synth/names.py`: common first names with invented surnames, so no combination is a real
public figure): 25 % of conversations use full names, the rest first names. Each conversation
also gets two names that the speakers may mention; no other person may be named.

## Generator: Qwen3.8-27B

**Choice:** [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B), and on a 40 GB A100
its official FP8 checkpoint [`Qwen/Qwen3.8-27B-FP8`](https://huggingface.co/Qwen/Qwen3.8-27B-FP8).

**License (checked 20 Dec 2026 on Hugging Face):** both repos say `license: apache-2.0`, and the
[`LICENSE`](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/LICENSE) file is the standard Apache
License 2.0 text ("Copyright 2026 Alibaba Cloud"). Apache 2.0 has no clause on model outputs, so
using them to train another model is allowed.

**Why this one:**
- Fits one Colab GPU: 27B parameters, about 56 GB in BF16, which fits the G4 (RTX PRO 6000,
  96 GB) and an 80 GB A100; the FP8 checkpoint (about 30 GB) fits a 40 GB A100. `synth/vllm_backend.py`
  picks BF16 at 75 GB of VRAM or more and FP8 below. vLLM runs at most 32 sequences at once by default (`--max-num-seqs`,
  `SYNTH_MAX_NUM_SEQS` or `MAX_NUM_SEQS` in the notebook): with vLLM's own default of 256, the FP8
  model does not start on a 40 GB A100 ("exceeds available Mamba cache blocks (62)").
- Runs on vLLM: the model card gives `vllm serve` and links a vLLM recipe; a current PyPI release is
  enough (Qwen3.5 needed a nightly build).
- Multilingual (the card claims 201 languages and dialects; Turkish is not named in it, so the trial
  run is where we judge the Turkish).
- A dense 27B writes more natural text than the 35B-A3B MoE (3B active) and needs no multi-GPU
  setup.
- Thinking is on by default; we switch it off (`enable_thinking=False` in the chat template), and
  every request is constrained to the answer's JSON schema (vLLM structured outputs).

Caveat: the baseline we compare against is a prompted Qwen3.5-9B, so training data from the Qwen family may give our model that family's habits. MeetMind's hand-written test set is the protection against this. Keep the comparison on that set.

## Pipeline

```
plan ──> generate (T=0.9) ──> noise (code, 20 %) ──> code checks ──> relabel (T=0) ──> agree? ──> candidates.jsonl
                                                                                         │
            review.json (150) <── select (quotas, dedup) <──────────────────────────────┘
                 │ humans
                 v
            finalize ──> train.jsonl (450) + val.jsonl (50)
```

1. **Plan** (`python -m synth plan`): about 900 slots (quota × 1.8 per cell, because examples get
   dropped), each with a language, case, noise flag, sector, speaker names, the two names that may
   be mentioned, line count and seed.
   Deterministic (seed 0).
2. **Generate**: the model writes the conversation and its label in one JSON answer
   (`prompts/generate_system.txt`, `generate_user.txt`, `cases.json`, and the shared
   `rules.txt`). The answer has three keys in order: `transcript`, `commitments` (every line where
   someone takes, is given or shares a task, or the group agrees one must be done, including ones
   the case did not ask for), then `label`, which must have an item for each. Listing them first
   is what makes the label cover commitments the case did not plan. Speakers must never narrate
   the case ("kimse almadı bu işi"). The rules' examples are invented: MeetMind's pilot/test
   conversations are never shown to the model.
3. **Noise** (`synth/noise.py`, for noisy slots): the text after each `Speaker:` label is
   lowercased with its language's rules (English `I` → `i`, Turkish `I` → `ı`; per clause in mixed
   meetings, and the English pronoun `I` always `i`), loses all punctuation except in times
   (`17:00` stays), and gets a few Whisper-like misspellings (dropped Turkish
   letters, spoken forms like `yapıcam`, doubled or dropped letters, `de/da` joined) and a filler or
   two. Done by code rather than by the model, so the rate is controlled. Owner names and deadline
   words are never misspelled, so the label still fits the transcript.
4. **Code checks** (`synth/checks.py`). They run before the relabel, so a rejected example costs
   no relabel:
   - valid JSON with exactly MeetMind's keys and types, plus a `commitments` list; task ≤ 14
     words; no owner listed twice;
   - a transcript written on one line (`"Ayşe: ... Kaan: ..."`) is first split on the planned
     speakers' `Name:` turns (other colons, like `17:00` or `Not:`, stay); then every line is
     `Speaker: text`; 3–12 lines; 2–4 speakers, all of them planned, all talking;
   - **no narration**: no line describes the case from outside (`kimse almadı bu işi`, `kimse söz
     almıyor`, `bu öneri reddedildi`, `nobody volunteers`, `the proposal was rejected`), and no stage
     directions (text in brackets or asterisks). Checked on the clean transcript;
   - **names**: every owner is a planned speaker or a planned mentionable name, and no known
     public figure's surname appears (`synth/names.py: PUBLIC_FIGURES`, a safety net);
   - commitments listed but the label is empty: rejected;
   - **owners appear in the transcript** (speaker labels count; Turkish suffixes allowed: `Can'a`);
   - **the deadline appears as a phrase**: its words in order, up to suffixes, at most two other
     words between them, `kadar`/`by`/`until` ignored, and times and dates kept whole
     (`yarın saat 17:00` is found in `yarın saat 17:00'ye kadar`; `00` is not a word of its own).
     A translated deadline fails: deadlines stay as spoken, in whatever language they were said;
   - **task language** (LABELING.md, "Task language"): Turkish tasks in `tr` meetings, English in
     `en`. In `mixed` meetings a task must be in the language of the sentence it shares the most words
     with, and a task that shares no words with any sentence (a translation) fails. A small heuristic
     guesses the language (Turkish letters and endings vs English function words); a task too short
     to tell never fails. In noisy transcripts there is no punctuation, so the whole line is the
     sentence;
   - the label fits the case (no_tasks → empty; shared → an item with ≥ 2 owners; unowned → an
     item with owner `[]`; simple → every item owned);
   - **not close to MeetMind's pilot/test files** (below).
5. **Relabel**: the same model labels the final transcript alone, at temperature 0, with
   `prompts/label_system.txt`. It gets the full rules and the invented examples from
   `prompts/rules.txt`, the same text the generator gets: infinitive task form, deadline without
   case ending and without `kadar`/`by`/`until`, final owner and deadline after a change, owner
   `[]` for an agreed task nobody took, and "needs doing" does not make an owner. It also gets a
   note that the text may come from ASR.
6. **Agree?** (`synth/text.py: labels_agree`): the same number of items, and either
   - every task pairs one-to-one at similarity ≥ 0.5 with the same owners and deadline, under
     MeetMind's matching rules (suffix-tolerant words, weekdays, negation, `önce`/`sonra`)
     (`agree`), or
   - the items pair one-to-one on owner and deadline alone, whatever the task wording
     (`agree_owner_deadline`). Two phrasings of the same task often share too few words for the
     matcher. A pair with no deadline on either side must also share at least one content word
     between the two task texts (function words dropped, up to suffixes, Turkish and English
     lowercasing folded together: `depoyu` = `depo`, `Invoice` = `invoice`).

   The generator's label is kept either way. The agreement kind goes into `note`, and
   `review.md` flags `agree_owner_deadline` items so that their task wording gets a look. The
   example is dropped if the labels disagree. `synth/text.py` reimplements those rules from MeetMind's
   README, because MeetMind is private and this repo is public.
7. **Select** (`python -m synth select`): removes near-duplicates among passing candidates, then
   fills every (language, case) cell to its quota with its noisy share. A cell short of candidates
   is reported as a shortfall; generate more slots for that cell. 150 of the 500 go to the review
   file, spread over language, case and noise in proportion.
8. **Human review**: give each item in `data/review/review.json` a verdict: `ok`, `fix` (with
   the corrected `action_items` in `review.label`) or `drop`.
9. **Finalize** (`python -m synth finalize --meetmind PATH`): applies the fixes, replaces each
   dropped example with an unreviewed spare from the same cell, and runs every check again on the
   500 (format, grounding, leaks, near-duplicates, unique ids). It writes val = 50 reviewed
   examples (35 tr, 10 en, 5 mixed, spread over cases) and train = the other 450.

### Duplicates and leaks

Similarity is Jaccard over character 5-grams of the normalised text, speaker labels removed.

| Check | Rule |
|---|---|
| duplicate among generated | same normalised text, or similarity ≥ 0.50: the later one is dropped |
| leak vs MeetMind | same normalised text (MeetMind's own digest), similarity ≥ 0.25, or any whole line of ≥ 6 words shared: dropped |

Calibration: unrelated pilot conversations score 0.02 (median) to 0.065 (max) against each
other. A pilot conversation with its names and one deadline changed scores far above 0.25.

The leak reference is MeetMind's `eval/llm/pilot/*.jsonl`, `pilot/raw/*.jsonl`, `test/*.jsonl`
and `example/*.jsonl`. They are read from a local checkout (the notebook clones only `eval/llm`,
outside this repo). They are kept in memory as fingerprints, and error messages never quote them.
`generate` and `finalize` refuse to run without `--meetmind`; only a trial plan may run with
`--no-leak-check`. A wrong path is an error, not a silently skipped check. The test set is still
empty in MeetMind. **Run `finalize` again against an up-to-date MeetMind checkout once the test
set is written**, before training.

## Running

```bash
python -m unittest discover -s tests -v        # CPU, standard library only
```

GPU steps run in [`notebooks/01_generate_data.ipynb`](../notebooks/01_generate_data.ipynb) on Colab
(trial mode: 20 conversations covering every case and language). By hand:

```bash
python -m synth plan [--trial 20]
python -m synth generate --meetmind ../meet-mind            # GPU, vLLM; resumes if stopped
python -m synth report
python -m synth select
# ... review data/review/review.json ...
python -m synth finalize --meetmind ../meet-mind
```

`data/work/` (plans, raw candidates) is git-ignored. Commit `selected.jsonl`, `spares.jsonl`,
`review/` and, after review, `train.jsonl`, `val.jsonl` and `stats.json`.

## Known limits

- **Owner-and-deadline agreement is looser.** When two items share an owner and a deadline, the
  task texts are not compared, so a different task by the same person with the same deadline
  still pairs up. Pairs with no deadline must share at least one content word, but one word is
  little evidence. The review flags these items.
- **Self-agreement is not correctness.** The generator and the relabeler are the same model, so
  they can share an error and still agree (e.g. both treat a proposal as accepted). The human
  review (150 examples) is the real quality check. If its drop or fix rate is high, change the
  prompts and generate again rather than training on the rest.
- **Tasks are in the conversation's language** (LABELING.md, "Task language"), unlike MeetMind's
  written rule (Turkish tasks). MeetMind's English and mixed gold labels must follow the same rule;
  its matcher compares words and does not translate. This is
  worth confirming with the MeetMind labellers before the English test meetings are labelled.
- **Noise is synthetic.** It looks like Whisper drafts but is not; real MeetMind transcripts would
  be better for the noisy 20 %, but they are private and must not be used here.
- **Some cases are checked only by the model.** "changed" and "rejected_proposal" have no code
  check beyond the label shape; the relabel and the review cover them.
