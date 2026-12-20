"""Turkish-aware text normalisation and label comparison.

Written from the matching rules in MeetMind's eval/README.md (section 3, "How a predicted task
is matched to a gold task"), so that "two labels agree" here means what "a prediction is right"
means in MeetMind's evaluation:

- normalise: NFC, I->ı and İ->i before lowercasing, apostrophes dropped, other punctuation -> space,
  fillers (ee, ıı, hmm, ...) dropped;
- words are the same up to suffixes: equal, one a prefix (>= 4 letters) of the other, or a common
  prefix of >= 6 letters; weekdays must be the same day; negated verbs never match positive ones;
- task similarity = Dice over content words; a pair needs similarity >= 0.5; the one-to-one
  assignment with the most pairs (then the highest total similarity) is used;
- owners agree when the lists pair up one-to-one (a first name matches the full name);
- deadlines agree on the same words up to suffixes, ignoring "kadar" and the like, with
  "önce"/"sonra" kept.

Standard library only.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from functools import lru_cache

MATCH_THRESHOLD = 0.5

_APOSTROPHES = "'’ʼ`´"
_FILLER = re.compile(r"^(e+|ı+|a+h*|e+h+|h*m+|u+h+|u+m+|ö+|ı+h+|h+ı+(?:[hğmn]+ı*)*)$")

STOPWORDS = frozenset(
    """
    ve veya ile için bir bu şu o da de ki mi mı mu mü ne gibi daha çok en her hem ya
    kadar önce sonra içinde gün günü olarak şey şeyi ama fakat lazım gerek gerekiyor
    the a an and or to of for by on in
    """.split()
)
# In deadlines "önce"/"sonra" change the meaning and "gün" counts ("3 gün içinde").
DEADLINE_STOPWORDS = STOPWORDS - {"önce", "sonra", "gün", "günü"}

WEEKDAYS = ("pazartesi", "salı", "çarşamba", "perşembe", "cuma", "cumartesi", "pazar")
_WEEKDAY_ENDING = re.compile(
    r"(?:l[ae]r)?(?:[ıiuü]|y[ıiuü]|y?[ae]|[dt][ae]n?|[dt][ae]ki|n[ıiuü]n|s[ıiuü]|s[ıiuü]n[ae]|n[ae]|ki)?"
)
# stem + me/ma + a verb ending: göndermemek, göndermedi, göndermeyecek, göndermez, göndermesin
_NEGATION = re.compile(r"...m[ea](?:m[ea]|d[ıiuü]|y[ae]c[ae]k|z(?![ıiuüae])|s[ıi]n(?:l[ae]r)?$)")


def turkish_lower(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    return text.replace("I", "ı").replace("İ", "i").lower()


def tokens(text: str | None, *, drop_fillers: bool = True) -> list[str]:
    text = turkish_lower(text or "")
    for a in _APOSTROPHES:
        text = text.replace(a, "")
    text = "".join(ch if ch.isalnum() else " " for ch in text)
    return [w for w in text.split() if not (drop_fillers and _FILLER.match(w))]


def normalize(text: str | None) -> str:
    return " ".join(tokens(text))


def content_tokens(text: str | None) -> list[str]:
    return [t for t in tokens(text) if t not in STOPWORDS]


def weekday(token: str) -> str | None:
    """cumaya -> cuma, cumartesiye -> cumartesi; None for pazarlama, salınım, ..."""
    for day in sorted(WEEKDAYS, key=len, reverse=True):
        if token.startswith(day) and _WEEKDAY_ENDING.fullmatch(token[len(day):]):
            return day
    return None


def deadline_tokens(text: str | None) -> list[str]:
    words = [t for t in tokens(text) if t not in DEADLINE_STOPWORDS]
    if any(weekday(w) for w in words):  # "cuma gününe kadar" = "cuma"
        words = [w for w in words if not w.startswith("gün")]
    return words


def negated(token: str) -> bool:
    return bool(_NEGATION.search(token))


@lru_cache(maxsize=65536)
def token_match(a: str, b: str) -> bool:
    if a == b:
        return True
    wa, wb = weekday(a), weekday(b)
    if wa or wb:
        return wa == wb
    if negated(a) != negated(b):
        return False
    short, long_ = sorted((a, b), key=len)
    if len(short) >= 4 and long_.startswith(short):
        return True
    common = 0
    for x, y in zip(a, b):
        if x != y:
            break
        common += 1
    return common >= 6


def matched_count(a: Sequence[str], b: Sequence[str]) -> int:
    """One-to-one word matches, greedy in order."""
    free = list(b)
    hits = 0
    for t in a:
        for j, u in enumerate(free):
            if token_match(t, u):
                del free[j]
                hits += 1
                break
    return hits


def similarity(a: str, b: str) -> float:
    ta, tb = content_tokens(a), content_tokens(b)
    if not ta or not tb:
        return 0.0
    return 2 * matched_count(ta, tb) / (len(ta) + len(tb))


def same_deadline(a: str | None, b: str | None) -> bool:
    ta, tb = deadline_tokens(a), deadline_tokens(b)
    if not ta or not tb:
        return not ta and not tb
    return len(ta) == len(tb) == matched_count(ta, tb)


def same_person(a: str, b: str) -> bool:
    ta, tb = sorted((tokens(a), tokens(b)), key=len)
    return bool(ta) and matched_count(ta, tb) == len(ta)


def same_owner(a: Sequence[str], b: Sequence[str]) -> bool:
    if len(a) != len(b):
        return False
    free = list(b)
    for name in a:
        j = next((j for j, other in enumerate(free) if same_person(name, other)), None)
        if j is None:
            return False
        del free[j]
    return True


def match_tasks(a: Sequence[str], b: Sequence[str], threshold: float = MATCH_THRESHOLD) -> list[tuple[int, int]]:
    """One-to-one pairs (index in a, index in b) with similarity >= threshold: the assignment
    with the most pairs, then the highest total similarity. Exact search over subsets; labels
    here have a handful of items, so this is instant (it refuses more than 14 on the smaller side)."""
    if not a or not b:
        return []
    swap = len(a) > len(b)
    rows, cols = (b, a) if swap else (a, b)
    if len(rows) > 14:
        raise ValueError("too many action items to compare exactly")
    sims = [[similarity(r, c) for c in cols] for r in rows]

    @lru_cache(maxsize=None)
    def best(i: int, used: int) -> tuple[int, float, tuple[tuple[int, int], ...]]:
        if i == len(rows):
            return 0, 0.0, ()
        top = best(i + 1, used)  # row i left unmatched
        for j, s in enumerate(sims[i]):
            if s >= threshold and not used >> j & 1:
                n, total, pairs = best(i + 1, used | 1 << j)
                cand = (n + 1, total + s, ((i, j),) + pairs)
                if cand[:2] > top[:2]:
                    top = cand
        return top

    pairs = best(0, 0)[2]
    return sorted((c, r) if swap else (r, c) for r, c in pairs)


def labels_agree(a: Sequence[dict], b: Sequence[dict]) -> tuple[bool, str]:
    """Two labels (lists of {"task", "owner", "deadline"}) agree when every item pairs up
    one-to-one and each pair has the same owner and the same deadline. Returns (agree, reason)."""
    if len(a) != len(b):
        return False, f"item count {len(a)} vs {len(b)}"
    if not a:
        return True, "both empty"
    pairs = match_tasks([x["task"] for x in a], [y["task"] for y in b])
    if len(pairs) != len(a):
        return False, f"only {len(pairs)} of {len(a)} tasks match"
    for i, j in pairs:
        if not same_owner(a[i]["owner"], b[j]["owner"]):
            return False, f"owner differs: {a[i]['owner']} vs {b[j]['owner']}"
        if not same_deadline(a[i]["deadline"], b[j]["deadline"]):
            return False, f"deadline differs: {a[i]['deadline']!r} vs {b[j]['deadline']!r}"
    return True, "agree"
