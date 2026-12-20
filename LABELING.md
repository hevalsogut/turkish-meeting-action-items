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
| `task` | short, using the transcript's words, in the conversation's language (see "Task language") |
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

## Task language

Write `task` in the language of the conversation; keep `deadline` exactly as spoken.

| Conversation | `task` | `deadline` |
|---|---|---|
| Turkish (`tr`) | Turkish: `"sunum slaytlarını hazırlamak"` | as said: `"cuma"` |
| English (`en`) | English: `"prepare the presentation slides"` | as said: `"Friday"`, `"by end of day"` |
| Mixed (`mixed`) | the language of the sentence where the task was said (or given and accepted) | as said, in whatever language it was said |

Mixed example:

```text
Selin: Kaan, can you send the invoice to the client today?
Kaan: Sure. Ben de yarın sözleşmeyi Murat'a ileteceğim.
```

```json
{"action_items": [
  {"task": "send the invoice to the client", "owner": ["Kaan"], "deadline": "today"},
  {"task": "sözleşmeyi Murat'a iletmek", "owner": ["Kaan"], "deadline": "yarın"}]}
```

When a task is asked in one language and accepted in the other, use the sentence that says what
the task is (usually the request). A deadline is never translated, even when it is said in a
different language from the task (`"task": "raporu göndermek", "deadline": "end of day"`).

## How labels are compared (why the wording matters)

MeetMind matches a predicted task to a gold task by the words they share, up to Turkish
suffixes (`rapor` = `raporu`); it does not know synonyms. Owners match when every word of the
shorter name is in the longer one (`Ayşe` = `Ayşe Kaya`). Deadlines match on the same words up to
suffixes (`cuma` = `cuma gününe kadar` = `cumaya kadar`), but `önce`/`sonra` count and
`haftaya` ≠ `gelecek hafta`. So: write tasks with the transcript's words, and write deadlines
with the words that were said.

## Notes for this repo

- Task language is the one rule that differs from MeetMind's text, which says `task` is in
  Turkish (see "Task language"). MeetMind's English and mixed gold labels must follow the same
  rule, or English tasks will not match in its evaluation (its matcher compares words; it does not
  translate).
- Generated data is never marked `unsure`: an example the model is not sure about is dropped,
  not kept with a flag.
