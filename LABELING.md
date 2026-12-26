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
| `task` | short infinitive phrase from the transcript's words, in the conversation's language (see "Task language" and "Task form") |
| `owner` | names as said in the transcript; `[]` if nobody is named; several names for shared work |
| `deadline` | as said (`"cuma"`, `"yarın"`, `"20 Ocak"`), not converted to a date, without the case ending and without `kadar`/`by`/`until` (see "Deadline form"); `null` if none |
| `unsure` | `true` when the labeller was not sure (e.g. "sonra bakarız") |
| `note` | free text for labellers (string or null); never read by the model |

The keys are exactly these (`language` optional); an action item has exactly `task`, `owner`
and `deadline`.

## What is an action item

An action item is a concrete task that someone agreed or was asked to do after the meeting.
Ideas, opinions, past work and things done during the meeting are not action items.

- A change of role or status is not a task (`artık muhasebe ekibindeyim`).
- A question or proposal nobody said yes to is not a task (`logoyu yeşile çevirsek mi?`).
- Saying something "needs doing" doesn't make you the owner; the owner must accept it or be
  given it (`Arda: Envanteri saymak lazım. Defne: Ben sayarım.`: Defne, not Arda;
  `Lena: Someone should renew the domain. Omar: I'll do it.`: Omar, not Lena).
- If the task changes hands, the owner is the final one
  (`Pelin: Salonu ben ayarlarım. Sinan: Sen izindesin, ben ayarlarım.`: Sinan).
- A task the group agrees must be done but nobody takes or is given keeps owner `[]`.
- A deadline goes only on the task it was said for; if it changes, only the final one.
- Every action item in the meeting is labelled, not only the main one.

(The first five rules and their examples are MeetMind's, as of its `eval/README.md` on
22 Dec 2026.)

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

## Task form

An infinitive phrase made from the transcript's words, with no subject and no deadline inside:
Turkish `-mek/-mak` (`"teklifi müşteriye göndermek"`), English the bare verb
(`"send the quote to the client"`).

## Deadline form

The words that were said for the deadline, in the language they were said, minus the case
ending on the day or date and minus `kadar`, `by`, `until`:

| Said | `deadline` |
|---|---|
| cumaya kadar | `"cuma"` |
| 20 Ocak'a kadar | `"20 Ocak"` |
| ay sonuna kadar | `"ay sonu"` |
| by Friday | `"Friday"` |
| yarın saat 17:00'ye kadar | `"yarın saat 17:00"` |
| toplantıdan önce / before the demo | `"toplantıdan önce"` / `"before the demo"` (kept: `önce`, `sonra`, `before`, `after` change the meaning) |

MeetMind's own rule is "as said". Its matcher already treats these forms as equal
(`cuma` = `cumaya kadar`), so the bare form scores the same there. It just keeps our labels
consistent.

## How labels are compared (why the wording matters)

MeetMind matches a predicted task to a gold task by the words they share, up to Turkish
suffixes (`rapor` = `raporu`); it does not know synonyms. Owners match when every word of the
shorter name is in the longer one (`Ayşe` = `Ayşe Kaya`). Deadlines match on the same words up to
suffixes (`cuma` = `cuma gününe kadar` = `cumaya kadar`), but `önce`/`sonra` count and
`haftaya` ≠ `gelecek hafta`. So: write tasks with the transcript's words, and write deadlines
with the words that were said.

## Notes for this repo

- Task language: MeetMind uses the same rule (`task` in the conversation's language; in mixed
  meetings, the language of the sentence where the task was said).
- The prompts carry these rules and a few invented examples in one file, `prompts/rules.txt`,
  shared by the generator and the relabel step. Change it together with this file.
- Generated data is never marked `unsure`: an example the model is not sure about is dropped,
  not kept with a flag.
