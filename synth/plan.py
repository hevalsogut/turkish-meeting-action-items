"""The generation plan: how many examples of each kind, and one "slot" per conversation to write.

Final set (docs/synthetic_data.md): 500 examples = 350 tr + 100 en + 50 mixed, crossed with six
cases (20/20/15/15/15/15 %). About 20 % of each (language, case) cell gets Whisper-like noise.
We generate more slots than we keep (OVERSAMPLE), because examples are dropped when the
relabel disagrees or a check fails.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass

from .names import EN_FULL_NAMES, TR_FULL_NAMES, first_name

TOTAL = 500
LANGUAGE_COUNTS = {"tr": 350, "en": 100, "mixed": 50}
CASE_SHARES = {
    "simple": 0.20,
    "rejected_proposal": 0.20,
    "no_tasks": 0.15,
    "changed": 0.15,
    "shared": 0.15,
    "unowned": 0.15,
}
NOISY_SHARE = 0.20
REVIEW_COUNT = 150
VAL_COUNT = 50
OVERSAMPLE = 1.8
SPEAKERS = (2, 4)
LINES = (3, 12)

SECTORS = [
    "yazılım geliştirme", "bankacılık", "sigorta", "e-ticaret", "lojistik ve kargo", "perakende mağaza zinciri",
    "hastane yönetimi", "eczane zinciri", "ilaç sanayi", "otomotiv yedek parça", "inşaat şantiyesi",
    "mimarlık ofisi", "emlak", "otel işletmesi", "restoran ve catering", "turizm acentesi", "havayolu yer hizmetleri",
    "enerji ve elektrik dağıtımı", "tekstil üretimi", "gıda fabrikası", "tarım kooperatifi", "belediye hizmetleri",
    "üniversite bölüm toplantısı", "lise öğretmenler kurulu", "hukuk bürosu", "muhasebe ve mali müşavirlik",
    "insan kaynakları", "reklam ajansı", "yayıncılık", "televizyon yapımı", "oyun stüdyosu", "spor kulübü",
    "etkinlik organizasyonu", "sivil toplum kuruluşu", "telekom çağrı merkezi", "siber güvenlik ekibi",
    "veri bilimi ekibi", "donanım ve elektronik", "mobilya üretimi", "kozmetik markası", "veteriner kliniği",
    "lojistik depo yönetimi", "denizcilik ve liman", "startup kurucu ekibi", "kamu ihale birimi",
]

N_OTHERS = 2  # people the speakers may mention (not present), from the same name list


@dataclass(frozen=True)
class Slot:
    id: str
    language: str
    case: str
    noisy: bool
    sector: str
    speakers: tuple[str, ...]
    n_lines: int
    full_names: bool
    seed: int
    others: tuple[str, ...] = ()  # people who may be mentioned; only these and the speakers have names

    @property
    def names(self) -> tuple[str, ...]:
        return self.speakers + self.others

    def as_json(self) -> dict:
        d = asdict(self)
        d["speakers"] = list(self.speakers)
        d["others"] = list(self.others)
        return d

    @classmethod
    def from_json(cls, d: dict) -> Slot:
        return cls(**{**d, "speakers": tuple(d["speakers"]), "others": tuple(d.get("others", ()))})


def _round_table(row_totals: dict[str, int], col_shares: dict[str, float]) -> dict[tuple[str, str], int]:
    """Integer table whose rows sum to row_totals and columns to round(share * total)."""
    total = sum(row_totals.values())
    col_totals = {c: round(s * total) for c, s in col_shares.items()}
    diff = total - sum(col_totals.values())
    for c in sorted(col_shares, key=lambda c: -col_shares[c])[: abs(diff)]:
        col_totals[c] += 1 if diff > 0 else -1
    ideal = {(r, c): row_totals[r] * col_totals[c] / total for r in row_totals for c in col_totals}
    table = {k: math.floor(v) for k, v in ideal.items()}
    row_left = {r: row_totals[r] - sum(table[(r, c)] for c in col_totals) for r in row_totals}
    col_left = {c: col_totals[c] - sum(table[(r, c)] for r in row_totals) for c in col_totals}
    for k in sorted(ideal, key=lambda k: -(ideal[k] - table[k])):
        r, c = k
        if row_left[r] > 0 and col_left[c] > 0:
            table[k] += 1
            row_left[r] -= 1
            col_left[c] -= 1
    assert not any(row_left.values()) and not any(col_left.values()), "could not round the quota table"
    return table


def quotas(total: int = TOTAL) -> dict[tuple[str, str], int]:
    """Final examples per (language, case). Default: the 500-example plan."""
    scale = total / TOTAL
    rows = {lang: n for lang, n in LANGUAGE_COUNTS.items()}
    if total != TOTAL:
        rows = {lang: round(n * scale) for lang, n in LANGUAGE_COUNTS.items()}
        rows["tr"] += total - sum(rows.values())
    return _round_table(rows, CASE_SHARES)


def noisy_quota(cell_quota: int) -> int:
    return round(cell_quota * NOISY_SHARE)


def _people(rng: random.Random, language: str, n: int) -> tuple[tuple[str, ...], tuple[str, ...], bool]:
    """Speakers and mentionable others from the fixed invented-name list, distinct first names.
    English meetings mix in a few Turkish names (international teams)."""
    full = rng.random() < 0.25
    pool = list(EN_FULL_NAMES) + rng.sample(TR_FULL_NAMES, 6) if language == "en" else list(TR_FULL_NAMES)
    if language == "mixed":
        pool += rng.sample(EN_FULL_NAMES, 6)
    rng.shuffle(pool)
    picked, seen = [], set()
    for name in pool:
        if first_name(name) not in seen:
            picked.append(name)
            seen.add(first_name(name))
        if len(picked) == n + N_OTHERS:
            break
    if not full:
        picked = [first_name(x) for x in picked]
    return tuple(picked[:n]), tuple(picked[n:]), full


def make_plan(oversample: float = OVERSAMPLE, total: int = TOTAL, seed: int = 0, prefix: str = "syn") -> list[Slot]:
    """One slot per conversation to generate: each (language, case) cell gets
    ceil(quota * oversample) slots, of which the noisy share is the same as in the final set."""
    rng = random.Random(seed)
    slots: list[Slot] = []
    for (language, case), q in sorted(quotas(total).items()):
        n = math.ceil(q * oversample)
        n_noisy = math.ceil(noisy_quota(q) * oversample)
        for k in range(n):
            n_spk = rng.randint(*SPEAKERS)
            speakers, others, full = _people(rng, language, n_spk)
            n_lines = rng.randint(max(LINES[0], n_spk), LINES[1])
            slots.append(
                Slot(
                    id="",
                    language=language,
                    case=case,
                    noisy=k < n_noisy,
                    sector=rng.choice(SECTORS),
                    speakers=speakers,
                    n_lines=n_lines,
                    full_names=full,
                    seed=rng.randrange(2**31),
                    others=others,
                )
            )
    rng.shuffle(slots)
    return [Slot.from_json({**s.as_json(), "id": f"{prefix}-{i:04d}"}) for i, s in enumerate(slots, 1)]


def trial_plan(n: int = 20, seed: int = 0) -> list[Slot]:
    """A small plan that still covers every case and language: for trying the pipeline."""
    rng = random.Random(seed)
    cases = list(CASE_SHARES)
    langs = ["tr"] * 14 + ["en"] * 4 + ["mixed"] * 2
    slots = []
    for i in range(n):
        language = langs[i % len(langs)]
        n_spk = rng.randint(*SPEAKERS)
        speakers, others, full = _people(rng, language, n_spk)
        slots.append(
            Slot(
                id=f"trial-{i + 1:04d}",
                language=language,
                case=cases[i % len(cases)],
                noisy=i % 5 == 4,
                sector=rng.choice(SECTORS),
                speakers=speakers,
                n_lines=rng.randint(max(LINES[0], n_spk), LINES[1]),
                full_names=full,
                seed=rng.randrange(2**31),
                others=others,
            )
        )
    return slots
