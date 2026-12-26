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
DEADLINE_STOPWORDS_TEXT = " ".join(sorted(DEADLINE_STOPWORDS))

WEEKDAYS = ("pazartesi", "salı", "çarşamba", "perşembe", "cuma", "cumartesi", "pazar")
_WEEKDAY_ENDING = re.compile(
    r"(?:l[ae]r)?(?:[ıiuü]|y[ıiuü]|y?[ae]|[dt][ae]n?|[dt][ae]ki|n[ıiuü]n|s[ıiuü]|s[ıiuü]n[ae]|n[ae]|ki)?"
)
# stem + me/ma + a verb ending: göndermemek, göndermedi, göndermeyecek, göndermez, göndermesin
_NEGATION = re.compile(r"...m[ea](?:m[ea]|d[ıiuü]|y[ae]c[ae]k|z(?![ıiuüae])|s[ıi]n(?:l[ae]r)?$)")


def turkish_lower(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    return text.replace("I", "ı").replace("İ", "i").lower()


def english_lower(text: str) -> str:
    return unicodedata.normalize("NFC", text).lower()


def lower(text: str, language: str) -> str:
    """Lowercase with the rules of the text's language: Turkish maps I->ı and İ->i, English
    maps I->i ("I'll" must not become "ıll")."""
    return english_lower(text) if language == "en" else turkish_lower(text)


_TIME_SEP = re.compile(r"(?<=\d)[:.](?=\d)")


def phrase_tokens(text: str | None) -> list[str]:
    """Words for checking that a phrase occurs in a transcript: like tokens(), but times and
    dates stay one word with the separator removed ("17:00" -> "1700", "15.01" -> "1501", the
    same as a noisy "1700"), and dotted/dotless i are folded (ı -> i), so Turkish and English
    lowercasing of a name ("Isabel" -> "ısabel" / "isabel") compare equal."""
    text = _TIME_SEP.sub("", turkish_lower(text or ""))
    for a in _APOSTROPHES:
        text = text.replace(a, "")
    text = "".join(ch if ch.isalnum() else " " for ch in text)
    return [w.replace("ı", "i") for w in text.split() if not _FILLER.match(w)]


# Not part of a deadline phrase: "cumaya kadar" = "cuma", "by Friday" = "Friday".
PHRASE_SKIP = frozenset(w.replace("ı", "i") for w in DEADLINE_STOPWORDS_TEXT.split()) | {"by", "until", "till"}


def phrase_in(phrase: str | None, text: str, max_gap: int = 2) -> bool:
    """The phrase's words occur in the text in order, each up to suffixes, with at most max_gap
    other words between two of them (cuma -> "cuma gününe kadar"; "yarın saat 17:00" ->
    "yarın saat 17:00'de"; "end of day" -> "by the end of the day")."""
    want = [w for w in phrase_tokens(phrase) if w not in PHRASE_SKIP]
    if not want:
        return True
    have = phrase_tokens(text)
    for start, tok in enumerate(have):
        if not token_match(want[0], tok):
            continue
        pos, ok = start, True
        for w in want[1:]:
            nxt = next((j for j in range(pos + 1, min(len(have), pos + 2 + max_gap)) if token_match(w, have[j])), None)
            if nxt is None:
                ok = False
                break
            pos = nxt
        if ok:
            return True
    return False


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


def _perfect_matching(n: int, ok) -> bool:
    """Is there a one-to-one pairing of n left items with n right items where ok(i, j) for every
    pair? Exact search over subsets (labels have a handful of items)."""
    @lru_cache(maxsize=None)
    def go(i: int, used: int) -> bool:
        if i == n:
            return True
        return any(not used >> j & 1 and ok(i, j) and go(i + 1, used | 1 << j) for j in range(n))

    return go(0, 0)


# Function words that do not count as a shared content word (folded: ı -> i).
_CONTENT_SKIP = frozenset(w.replace("ı", "i") for w in STOPWORDS) | frozenset(
    "with at from about this that these those it its is are be will can up out into onto off".split()
)


def content_words(text: str | None) -> list[str]:
    """Content words for the shared-word test: Turkish/English lowercasing folded together
    (ı -> i, so "Invoice" and "invoice" are one word), times kept whole, function words dropped."""
    return [w for w in phrase_tokens(text) if w not in _CONTENT_SKIP]


def share_content_word(a: str, b: str) -> bool:
    """At least one content word in common, up to suffixes (depoyu = depo)."""
    wb = content_words(b)
    return any(token_match(x, y) for x in content_words(a) for y in wb)


AGREE_TASKS = "agree"  # tasks, owners and deadlines all pair up
AGREE_OWNER_DEADLINE = "agree_owner_deadline"  # same items by owner and deadline; task wording differs


def labels_agree(a: Sequence[dict], b: Sequence[dict]) -> tuple[bool, str]:
    """Two labels (lists of {"task", "owner", "deadline"}) agree when they have the same number
    of items and either
    - every task pairs up one-to-one (MeetMind's matching) with the same owner and deadline
      (reason "agree"), or
    - the items pair up one-to-one on owner and deadline alone, whatever the task wording
      (reason "agree_owner_deadline"): two phrasings of the same task often share too few words
      for the matcher, while the owner and deadline show it is the same set of commitments.
      A pair with no deadline on either side carries less evidence, so it must also share at
      least one content word between the two task texts.
    Returns (agree, reason); on disagreement the reason says why."""
    if len(a) != len(b):
        return False, f"item count {len(a)} vs {len(b)}"
    if not a:
        return True, AGREE_TASKS
    why = ""
    pairs = match_tasks([x["task"] for x in a], [y["task"] for y in b])
    if len(pairs) != len(a):
        why = f"only {len(pairs)} of {len(a)} tasks match"
    for i, j in pairs:
        if why:
            break
        if not same_owner(a[i]["owner"], b[j]["owner"]):
            why = f"owner differs: {a[i]['owner']} vs {b[j]['owner']}"
        elif not same_deadline(a[i]["deadline"], b[j]["deadline"]):
            why = f"deadline differs: {a[i]['deadline']!r} vs {b[j]['deadline']!r}"
    if not why:
        return True, AGREE_TASKS
    def same(i: int, j: int) -> bool:
        x, y = a[i], b[j]
        if not same_owner(x["owner"], y["owner"]) or not same_deadline(x["deadline"], y["deadline"]):
            return False
        if not deadline_tokens(x["deadline"]) and not deadline_tokens(y["deadline"]):
            return share_content_word(x["task"], y["task"])
        return True

    if _perfect_matching(len(a), same):
        return True, AGREE_OWNER_DEADLINE
    return False, why + "; owners and deadlines do not pair up either"
