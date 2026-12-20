# Labeling rules

These rules are the same as MeetMind's LLM action-item evaluation (`eval/README.md`, section 3, in
`hevalsogut/meet-mind`). The synthetic data, the human review and the trained model all follow
them, so the model is scored on the same definition it was trained on. If MeetMind changes its
rules, change this file and the prompts in `prompts/` together.

## Record format

One JSON object per line (UTF-8):

```json
{"id": "syn-0001", "transcript": "Ayşe: ...\nMert: ...", "language": "tr", "unsure": false, "note": "",
 "label": {"action_items": [{"task": "sunum slaytlarını hazırlamak", "owner": ["Zeynep Arslan"], "deadline": "cuma"}]}}
```

| Field | Rule |
|---|---|
| `id` | unique within a set and across sets |
| `transcript` | `Speaker: text` lines, as MeetMind exports them |
| `language` | optional: `tr` (default), `en` or `mixed` |
| `label.action_items` | `[]` when the meeting has none (keep such meetings: they test false alarms) |
| `task` | short, in Turkish, using the transcript's words |
| `owner` | names as said in the transcript; `[]` if nobody is named; several names for shared work |
| `deadline` | as said (`"cuma"`, `"yarın"`, `"20 Ocak"`), not converted to a date; `null` if none |
| `unsure` | `true` when the labeller was not sure (e.g. "sonra bakarız") |
| `note` | free text for labellers (string or null); never read by the model |

The keys are exactly these (`language` optional); an action item has exactly `task`, `owner`
and `deadline`.

## What is an action item

An action item is a concrete task that someone agreed or was asked to do after the meeting.
Ideas, opinions, past work and things done during the meeting are not action items.

- A change of role or status is not a task (`raporlamaya geçiyorum`).
- A question or proposal nobody said yes to is not a task (`deploy edelim mi?`).
- Saying something "needs doing" doesn't make you the owner; the owner must accept it or be
  given it.
- A deadline goes only on the task it was said for.

## How labels are compared (why the wording matters)

MeetMind matches a predicted task to a gold task by the words they share, up to Turkish
suffixes (`rapor` = `raporu`); it does not know synonyms. Owners match when every word of the
shorter name is in the longer one (`Ayşe` = `Ayşe Kaya`). Deadlines match on the same words up to
suffixes (`cuma` = `cuma gününe kadar` = `cumaya kadar`), but `önce`/`sonra` count and
`haftaya` ≠ `gelecek hafta`. So: write tasks with the transcript's words, and write deadlines
with the words that were said.

## Notes for this repo

- English meetings: the rule says `task` is in Turkish. We follow it as written (the prompts ask
  for a Turkish task for every language). If MeetMind's English gold labels end up written in
  English, change `TASK_LANGUAGE_RULE` in `synth/prompts.py` and this note together.
- Generated data is never marked `unsure`: an example the model is not sure about is dropped,
  not kept with a flag.
