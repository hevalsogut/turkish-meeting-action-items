"""Code checks on generated examples, and the leak check against MeetMind's pilot/test files.

Every check returns a list of problems (empty = passed). Problem messages never quote MeetMind
transcripts: this repo is public and those files must not end up in it, not even in a log.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .plan import LINES, SPEAKERS, Slot
from .names import PUBLIC_FIGURES
from .text import english_lower, normalize, phrase_in, phrase_tokens, same_person, tokens, turkish_lower

RECORD_KEYS = {"id", "transcript", "label", "unsure", "note"}
OPTIONAL_KEYS = {"language"}
ITEM_KEYS = {"task", "owner", "deadline"}
LANGUAGES = ("tr", "en", "mixed")
LINE_RE = re.compile(r"^([^:\n]{1,60}):\s*(\S.*)$")
MAX_TASK_WORDS = 14

# Near-duplicate thresholds (Jaccard over character 5-grams of the normalised text, speaker
# labels removed). Unrelated Turkish conversations score about 0.02-0.10.
DUP_THRESHOLD = 0.50  # between two generated examples
LEAK_THRESHOLD = 0.25  # between a generated example and a MeetMind pilot/test conversation
LEAK_LINE_WORDS = 6  # any line of >= this many words shared verbatim (normalised) is a leak


# --------------------------------------------------------------------------- format


def record_errors(obj: object) -> list[str]:
    """Valid MeetMind record: exact keys and types (eval/README.md section 3)."""
    if not isinstance(obj, dict):
        return ["record is not a JSON object"]
    errors = []
    if set(obj) - OPTIONAL_KEYS != RECORD_KEYS:
        errors.append(f"keys must be {sorted(RECORD_KEYS)} (+language), got {sorted(obj)}")
    if not isinstance(obj.get("id"), str) or not obj["id"].strip():
        errors.append("id must be a non-empty string")
    if not isinstance(obj.get("transcript"), str) or not obj["transcript"].strip():
        errors.append("transcript must be a non-empty string")
    if obj.get("language", "tr") not in LANGUAGES:
        errors.append("language must be tr, en or mixed")
    if not isinstance(obj.get("unsure"), bool):
        errors.append("unsure must be a boolean")
    if obj.get("note") is not None and not isinstance(obj.get("note"), str):
        errors.append("note must be a string or null")
    label = obj.get("label")
    if not isinstance(label, dict) or set(label) != {"action_items"} or not isinstance(label["action_items"], list):
        errors.append('label must be {"action_items": [...]}')
        return errors
    errors += items_errors(label["action_items"])
    return errors


def items_errors(items: object) -> list[str]:
    if not isinstance(items, list):
        return ["action_items must be a list"]
    errors = []
    for i, it in enumerate(items):
        where = f"action_items[{i}]"
        if not isinstance(it, dict) or set(it) != ITEM_KEYS:
            errors.append(f"{where}: keys must be task, owner, deadline")
            continue
        if not isinstance(it["task"], str) or not it["task"].strip():
            errors.append(f"{where}: task must be a non-empty string")
        elif len(it["task"].split()) > MAX_TASK_WORDS:
            errors.append(f"{where}: task longer than {MAX_TASK_WORDS} words")
        if not isinstance(it["owner"], list) or not all(isinstance(o, str) and o.strip() for o in it["owner"]):
            errors.append(f"{where}: owner must be a list of non-empty strings")
        elif len({tuple(tokens(o)) for o in it["owner"]}) != len(it["owner"]):
            errors.append(f"{where}: an owner is listed twice")
        d = it["deadline"]
        if d is not None and (not isinstance(d, str) or not d.strip()):
            errors.append(f"{where}: deadline must be a non-empty string or null")
    return errors


def parse_json_object(text: str) -> dict | None:
    """The first JSON object in a model answer (tolerates ``` fences and a <think> block)."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            obj = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    return obj if isinstance(obj, dict) else None


# --------------------------------------------------------------------------- transcript


def speaker_lines(transcript: str) -> list[tuple[str, str]] | None:
    out = []
    for line in transcript.strip().splitlines():
        if not line.strip():
            continue
        m = LINE_RE.match(line.strip())
        if not m:
            return None
        out.append((m.group(1).strip(), m.group(2).strip()))
    return out


def transcript_errors(transcript: str, slot: Slot | None = None) -> list[str]:
    lines = speaker_lines(transcript)
    if lines is None:
        return ["a line is not 'Speaker: text'"]
    errors = []
    if not LINES[0] <= len(lines) <= LINES[1]:
        errors.append(f"{len(lines)} lines (allowed {LINES[0]}-{LINES[1]})")
    speakers = {s for s, _ in lines}
    if not SPEAKERS[0] <= len(speakers) <= SPEAKERS[1]:
        errors.append(f"{len(speakers)} speakers (allowed {SPEAKERS[0]}-{SPEAKERS[1]})")
    if slot is not None:
        unknown = speakers - set(slot.speakers)
        if unknown:
            errors.append(f"speakers not in the plan: {sorted(unknown)}")
        if len(speakers) != len(slot.speakers):
            errors.append(f"{len(speakers)} of {len(slot.speakers)} planned speakers talk")
    return errors


def _name_in(name_tok: str, transcript_toks: Sequence[str]) -> bool:
    # A name may carry a Turkish suffix (Can'a -> cana, Burak'ın -> burakın); short names too.
    return any(t == name_tok or (t.startswith(name_tok) and len(t) - len(name_tok) <= 4) for t in transcript_toks)


def grounding_errors(transcript: str, items: Sequence[dict]) -> list[str]:
    """Owners appear in the transcript (speaker labels count) and each deadline appears as a
    phrase: its words in order, up to suffixes, "kadar"/"by"/"until" ignored, times kept whole
    ("yarın saat 17:00" is found in "yarın saat 17:00'de"; its "00" is not a word of its own)."""
    toks = phrase_tokens(transcript)
    errors = []
    for i, it in enumerate(items):
        for name in it["owner"]:
            if not all(_name_in(t, toks) for t in phrase_tokens(name)):
                errors.append(f"action_items[{i}]: owner {name!r} not in transcript")
        if it["deadline"] is not None and not phrase_in(it["deadline"], transcript):
            errors.append(f"action_items[{i}]: deadline {it['deadline']!r} not in transcript as a phrase")
    return errors


def owner_name_errors(items: Sequence[dict], allowed: Sequence[str]) -> list[str]:
    """Owners must be people from the plan (speakers or the people they may mention)."""
    return [
        f"action_items[{i}]: owner {name!r} is not a planned name"
        for i, it in enumerate(items)
        for name in it["owner"]
        if not any(same_person(name, a) for a in allowed)
    ]


def public_figure_errors(transcript: str) -> list[str]:
    toks = tokens(transcript)
    hits = sorted({f for f in PUBLIC_FIGURES if _name_in(f, toks)})
    return [f"names a public figure: {', '.join(hits)}"] if hits else []


# ------------------------------------------------------------------ narration

# Speakers must not describe the meeting from outside ("kimse almadı bu işi"): the model writes
# these to make the case obvious, and a trained model would learn to rely on them.
_NARRATION = [
    re.compile(
        r"\bkimse(?:ler)?\b.{0,40}?\b(?:al(?:ma|mı)|üstlen(?:me|mi)|sahiplen(?:me|mi)|söz\s+al(?:ma|mı)|gönüllü\s+ol(?:ma|mu)"
        r"|cevap\s+ver(?:me|mi)|yanıt\s+ver(?:me|mi)|ses\s+çıkar(?:ma|mı)|kabul\s+et(?:me|mi)|el\s+kaldır(?:ma|mı)|ilgilen(?:me|mi))"
    ),
    re.compile(r"\b(?:öneri|teklif|fikir)\w*\s+(?:reddedil|kabul\s+edilme|havada\s+kal|cevapsız\s+kal|yanıtsız\s+kal)"),
    re.compile(r"\bsahipsiz\s+kal"),
    re.compile(r"\b(?:sessizlik|sessiz\s+kalır|kimse\s+konuşmuyor)\b"),
    re.compile(
        r"\b(?:nobody|no\s+one|no-one)\b.{0,30}?\b(?:volunteer|take|took|pick|claim|accept|answer|respond|repl|step|sign)"
    ),
    re.compile(r"\b(?:proposal|suggestion|idea|offer)\s+(?:is|was|gets|got|has\s+been)\s+(?:rejected|ignored|declined|dropped|turned\s+down)"),
    re.compile(r"\b(?:silence|pause|everyone\s+nods|nobody\s+speaks)\b"),
]
_STAGE = re.compile(r"[()\[\]*]")


def narration_errors(transcript: str) -> list[str]:
    """Lines that narrate the case or carry stage directions. Run on the clean transcript."""
    errors = []
    for n, (_, text) in enumerate(speaker_lines(transcript) or [], 1):
        if _STAGE.search(text):
            errors.append(f"line {n}: stage direction or text in brackets")
            continue
        low = turkish_lower(text) + " " + english_lower(text)
        if any(p.search(low) for p in _NARRATION):
            errors.append(f"line {n}: narrates the situation")
    return errors


# ------------------------------------------------------------------ turns written on one line


def split_turns(transcript: str, speakers: Sequence[str]) -> str:
    """Puts every "Name:" turn of a planned speaker on its own line ("A: x B: y" -> two lines).
    Only the planned speaker names split, so "saat 17:00" and "Not: ..." stay put."""
    alts = "|".join(re.escape(s) for s in sorted(speakers, key=len, reverse=True))
    if not alts:
        return transcript
    turn = re.compile(rf"(?<![\w'’])(?:{alts}):")
    out = []
    for line in transcript.splitlines():
        cuts = [m.start() for m in turn.finditer(line) if m.start() > 0]
        start = 0
        for c in cuts:
            out.append(line[start:c].strip())
            start = c
        out.append(line[start:].strip())
    return "\n".join(x for x in out if x)


# ------------------------------------------------------------------ task language (LABELING.md)

_TR_LETTERS = set("çğıöşü")
_TR_WORDS = frozenset(
    "ve ile için bir bu şu da de ben sen biz siz onu bunu şunu mı mi mu mü ama gibi kadar sonra önce olarak lazım tamam".split()
)
_EN_WORDS = frozenset(
    "the a an to of for and with by on in at from about this that these those it is are be will can "
    "our their your my all new up out".split()
)
_TR_ENDING = re.compile(r"(m[ae]k|m[ae]s[ıi]|y[ae]c[ae]k|[ıiuü]yor|[ae]c[ae]ğ[ıi]m|l[ae]r[ıi]n?[ıi]?|d[ıiuü]m)$")
_EN_ENDING = re.compile(r"(ing|tion|ed|ly)$")
_SENTENCE = re.compile(r"(?<=[.?!])\s+")


def guess_language(text: str) -> str | None:
    """"tr", "en", or None when there is too little to tell. A small heuristic for task-sized
    texts: Turkish letters, Turkish infinitive/verb endings and function words vs English ones."""
    tr = en = 0
    # English lowercasing, so "I'll" is not read as Turkish "ıll"; Turkish words keep ç ğ ı ö ş ü.
    for w in tokens(english_lower(text)):
        if _TR_LETTERS & set(w) or w in _TR_WORDS or _TR_ENDING.search(w):
            tr += 1
        elif w in _EN_WORDS or _EN_ENDING.search(w):
            en += 1
    if tr == en:
        return None
    return "tr" if tr > en else "en"


def _sentences(transcript: str) -> list[str]:
    out = []
    for _, text in speaker_lines(transcript) or []:
        out += [s for s in _SENTENCE.split(text) if s.strip()]
    return out


def task_language_errors(transcript: str, language: str, items: Sequence[dict]) -> list[str]:
    """Tasks are in the conversation's language; in a mixed meeting, in the language of the
    sentence the task comes from (the sentence most similar to the task). Deadlines are not
    checked here: they stay as spoken, in any language. Unclear guesses never fail."""
    from .text import similarity

    errors = []
    sentences = _sentences(transcript) if language == "mixed" else []
    for i, it in enumerate(items):
        got = guess_language(it["task"])
        if got is None:
            continue
        if language in ("tr", "en"):
            want = language
        else:
            best = max(sentences, key=lambda s: similarity(it["task"], s), default="")
            if not best or similarity(it["task"], best) == 0:
                # a translated task shares no words with the sentence it came from
                errors.append(f"action_items[{i}]: task shares no words with any sentence (translated?)")
                continue
            want = guess_language(best)
        if want and got != want:
            errors.append(f"action_items[{i}]: task looks {got}, expected {want}")
    return errors


def case_errors(case: str, items: Sequence[dict]) -> list[str]:
    """Shape checks that follow from the planned case (the rest is the relabel's job)."""
    if case == "no_tasks" and items:
        return ["case no_tasks but the label has action items"]
    if case in ("simple", "changed", "shared", "unowned") and not items:
        return [f"case {case} but the label is empty"]
    if case == "shared" and not any(len(it["owner"]) >= 2 for it in items):
        return ["case shared but no item has two or more owners"]
    if case == "unowned" and not any(not it["owner"] for it in items):
        return ["case unowned but every item has an owner"]
    if case == "simple" and any(not it["owner"] for it in items):
        return ["case simple but an item has no owner"]
    return []


# --------------------------------------------------------------------------- duplicates, leaks


def shingles(transcript: str, n: int = 5) -> frozenset[str]:
    lines = speaker_lines(transcript) or [("", transcript)]
    text = " ".join(normalize(t) for _, t in lines)
    return frozenset(text[i : i + n] for i in range(max(1, len(text) - n + 1)))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def digest(transcript: str) -> str:
    """The same normalised digest MeetMind uses to catch a transcript in two sets."""
    return hashlib.sha256(" ".join(tokens(transcript)).encode()).hexdigest()


@dataclass
class Reference:
    """MeetMind pilot/test conversations, kept only as fingerprints (never written out)."""

    digests: set[str]
    shingle_sets: list[frozenset[str]]
    long_lines: set[str]
    files: list[str]

    @property
    def size(self) -> int:
        return len(self.shingle_sets)


def load_reference(meetmind_dir: str | Path) -> Reference:
    """Reads eval/llm/pilot/*.jsonl, pilot/raw/*.jsonl, test/*.jsonl and example/*.jsonl of a
    MeetMind checkout. Raises if the folder has no pilot file, so a wrong path cannot silently
    switch the leak check off."""
    root = Path(meetmind_dir)
    llm = root / "eval" / "llm" if (root / "eval" / "llm").is_dir() else root
    files = sorted(
        [*llm.glob("pilot/*.jsonl"), *llm.glob("pilot/raw/*.jsonl"), *llm.glob("test/*.jsonl"), *llm.glob("example/*.jsonl")]
    )
    if not any("pilot" in f.parts for f in files):
        raise FileNotFoundError(f"no MeetMind pilot files under {llm} (expected eval/llm/pilot/gold.jsonl)")
    ref = Reference(set(), [], set(), [str(f.relative_to(llm)) for f in files])
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            t = json.loads(line)["transcript"]
            ref.digests.add(digest(t))
            ref.shingle_sets.append(shingles(t))
            for _, text in speaker_lines(t) or []:
                norm = normalize(text)
                if len(norm.split()) >= LEAK_LINE_WORDS:
                    ref.long_lines.add(norm)
    return ref


def leak_errors(transcript: str, ref: Reference) -> list[str]:
    if digest(transcript) in ref.digests:
        return ["same transcript as a MeetMind pilot/test conversation"]
    sh = shingles(transcript)
    top = max((jaccard(sh, r) for r in ref.shingle_sets), default=0.0)
    if top >= LEAK_THRESHOLD:
        return [f"too close to a MeetMind pilot/test conversation (similarity {top:.2f})"]
    for _, text in speaker_lines(transcript) or []:
        if normalize(text) in ref.long_lines:
            return ["shares a whole line with a MeetMind pilot/test conversation"]
    return []


def near_duplicates(transcripts: Iterable[tuple[str, str]], threshold: float = DUP_THRESHOLD) -> dict[str, str]:
    """id -> id of the earlier example it duplicates (exact or near). The first one is kept."""
    kept: list[tuple[str, frozenset[str], str]] = []
    dup: dict[str, str] = {}
    for rid, t in transcripts:
        d, sh = digest(t), shingles(t)
        hit = next((kid for kid, ksh, kd in kept if kd == d or jaccard(sh, ksh) >= threshold), None)
        if hit:
            dup[rid] = hit
        else:
            kept.append((rid, sh, d))
    return dup
