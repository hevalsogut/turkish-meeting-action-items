"""Whisper-like transcript noise, applied by code after generation (deterministic per seed).

A noisy transcript keeps its "Speaker:" labels (MeetMind's diarization writes them), and the
text after each label is turned into what an ASR draft often looks like:
- lowercase with the language's rules (Turkish I->ı, English I->i; per clause in mixed meetings)
  and no punctuation, apostrophes included (Burak'a -> buraka); times stay whole (17:00);
- some misspelled words: dropped Turkish letters (ş->s, ı->i, ğ->g), spoken forms
  (yapacağım -> yapıcam), a doubled or dropped letter, "de/da" joined or split;
- an occasional filler (ee, ıı / uh, um).

Words that carry the label (owner names and deadline words) are lowercased and lose their
punctuation but are never misspelled, so the label stays checkable against the transcript.
The task text may differ from noisy words: MeetMind matches tasks up to suffixes, and the
relabel step (run on the noisy transcript) drops examples whose label no longer fits.
"""

from __future__ import annotations

import random
import re

from .checks import guess_language
from .text import lower, phrase_tokens, token_match

_ASCII_FOLD = str.maketrans({"ş": "s", "ı": "i", "ğ": "g", "ç": "c", "ö": "o", "ü": "u"})
_SPOKEN = [
    (re.compile(r"acağım$"), "ıcam"),
    (re.compile(r"eceğim$"), "icem"),
    (re.compile(r"acağız$"), "ıcaz"),
    (re.compile(r"eceğiz$"), "icez"),
    (re.compile(r"ıyorum$"), "ıyom"),
    (re.compile(r"iyorum$"), "iyom"),
    (re.compile(r"ıyor$"), "ıyo"),
    (re.compile(r"iyor$"), "iyo"),
    (re.compile(r"uyor$"), "uyo"),
    (re.compile(r"üyor$"), "üyo"),
]
_LINE = re.compile(r"^([^:\n]{1,60}):\s*(.*)$")


def _misspell(word: str, rng: random.Random, language: str) -> str:
    ops = ["fold", "double", "drop"]
    if language != "en":
        ops += ["spoken", "spoken", "fold"]
    op = rng.choice(ops)
    if op == "spoken":
        for pat, rep in _SPOKEN:
            if pat.search(word):
                return pat.sub(rep, word)
        op = "fold"
    if op == "fold" and word.translate(_ASCII_FOLD) != word:
        return word.translate(_ASCII_FOLD)
    if len(word) < 4:
        return word
    i = rng.randrange(1, len(word) - 1)
    if op == "double":
        return word[:i] + word[i] + word[i:]
    return word[:i] + word[i + 1:]


def protected_tokens(label_items: list[dict]) -> list[str]:
    """Owner-name and deadline words, as phrase_tokens (ı folded, times kept whole)."""
    out: list[str] = []
    for item in label_items:
        for name in item.get("owner") or []:
            out += phrase_tokens(name)
        out += phrase_tokens(item.get("deadline"))
    return out


_ENGLISH_I = re.compile(r"(?<![\w'’])I(?=['’](?:m|ll|ve|d)\b|(?![\w'’]))")
_CLAUSE = re.compile(r"(?<=[.?!,;])\s+")


def _clauses(text: str, language: str) -> list[tuple[str, str]]:
    """(clause, its language). In a mixed meeting each clause gets its own guess, so an English
    "I'll" is lowercased to "i'll" and a Turkish "Irmak" to "ırmak"; unclear clauses count as
    Turkish. Other meetings use their own language throughout."""
    if language != "mixed":
        return [(text, language)]
    text = _ENGLISH_I.sub("i", text)  # "I think saat 17:00 olur": the English pronoun inside a Turkish clause
    return [(c, guess_language(c) or "tr") for c in _CLAUSE.split(text) if c.strip()]


def _strip(raw: str) -> str:
    """Letters and digits only, but a ':' or '.' between digits stays (17:00, 15.01)."""
    return "".join(
        ch for i, ch in enumerate(raw)
        if ch.isalnum() or (ch in ":." and 0 < i < len(raw) - 1 and raw[i - 1].isdigit() and raw[i + 1].isdigit())
    )


def noisy_text(text: str, rng: random.Random, language: str, protect: list[str], p_word: float = 0.12) -> str:
    words = []
    for clause, lang in _clauses(text, language):
        for raw in lower(clause, lang).split():
            w = _strip(raw)
            if not w:
                continue
            key = "".join(phrase_tokens(w))
            keep = any(token_match(key, p) or key.startswith(p) for p in protect)
            if not keep and not any(ch.isdigit() for ch in w) and rng.random() < p_word:
                w = _misspell(w, rng, lang)
            words.append(w)
    # "de/da" joined to the previous word, as ASR drafts often do
    i = 1
    while i < len(words):
        if words[i] in ("de", "da") and rng.random() < 0.3:
            words[i - 1 : i + 1] = [words[i - 1] + words[i]]
        i += 1
    if words and rng.random() < 0.25:
        filler = rng.choice(["uh", "um"] if language == "en" else ["ee", "ıı", "şey"])
        words.insert(rng.randrange(len(words) + 1), filler)
    return " ".join(words)


def add_noise(transcript: str, label_items: list[dict], seed: int, language: str) -> str:
    rng = random.Random(seed)
    protect = protected_tokens(label_items)
    out = []
    for line in transcript.splitlines():
        m = _LINE.match(line.strip())
        if not m:
            out.append(line)
            continue
        speaker, text = m.groups()
        out.append(f"{speaker.strip()}: {noisy_text(text, rng, language, protect)}")
    return "\n".join(out)
