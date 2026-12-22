"""From passing candidates to the final files.

select:   candidates.jsonl -> data/selected.jsonl (500, exact quotas), data/spares.jsonl,
          data/review/review.json (150 to check by hand) + review.md (the same, readable)
finalize: review.json (filled in) -> data/train.jsonl, data/val.jsonl, data/stats.json

Final records are in MeetMind's format exactly (LABELING.md); the generation metadata goes in
`note` as "synthetic case=<case> noisy=<0|1> sector=<sector>".
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

from . import checks
from .plan import LANGUAGE_COUNTS, REVIEW_COUNT, TOTAL, VAL_COUNT, noisy_quota, quotas

VERDICTS = ("ok", "fix", "drop")
_NOTE = re.compile(r"case=(\S+) noisy=([01])")
_AGREEMENT = re.compile(r"agreement=(\S+)")

REVIEW_HOW_TO = [
    "Read each transcript and its label against LABELING.md (tasks in the conversation's language; in mixed meetings, the language of the sentence the task was said in; deadlines as spoken).",
    'Set review.verdict to "ok" (label right), "fix" (put the corrected action_items list in review.label) or "drop" (bad conversation: unnatural, wrong case, unfixable).',
    "review.comment is free text. Do not edit other fields.",
    "Then: python -m synth finalize (see docs/synthetic_data.md).",
]


def to_record(c: dict) -> dict:
    s = c["slot"]
    return {
        "id": s["id"],
        "transcript": c["transcript"],
        "language": s["language"],
        "unsure": False,
        "note": f"synthetic case={s['case']} noisy={int(s['noisy'])} agreement={c.get('agreement', 'agree')} sector={s['sector']}",
        "label": {"action_items": c["label"]},
    }


def meta(record: dict) -> tuple[str, str, bool]:
    m = _NOTE.search(record.get("note") or "")
    if not m:
        raise ValueError(f"{record['id']}: note has no case/noisy metadata")
    return record["language"], m.group(1), m.group(2) == "1"


def _write_jsonl(path: Path, records: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def passing(candidates: Sequence[dict]) -> tuple[list[dict], dict[str, str]]:
    """Candidates with status ok, minus near-duplicates of each other (first kept)."""
    ok = [c for c in candidates if c["status"] == "ok"]
    dup = checks.near_duplicates((c["slot"]["id"], c["transcript"]) for c in ok)
    return [c for c in ok if c["slot"]["id"] not in dup], dup


def select(candidates: Sequence[dict], total: int = TOTAL, seed: int = 0) -> tuple[list[dict], list[dict], list[str]]:
    """Fill every (language, case) cell to its quota, with its noisy share. Returns
    (selected records, spare records, shortfall messages)."""
    rng = random.Random(seed)
    pool, _ = passing(candidates)
    cells: dict[tuple[str, str, bool], list[dict]] = defaultdict(list)
    for c in pool:
        s = c["slot"]
        cells[(s["language"], s["case"], bool(s["noisy"]))].append(c)
    selected, spares, short = [], [], []
    for (lang, case), q in sorted(quotas(total).items()):
        want = {True: noisy_quota(q), False: q - noisy_quota(q)}
        for noisy, n in want.items():
            have = sorted(cells[(lang, case, noisy)], key=lambda c: c["slot"]["id"])
            rng.shuffle(have)
            selected += have[:n]
            spares += have[n:]
            if len(have) < n:
                short.append(f"{lang}/{case}/{'noisy' if noisy else 'clean'}: {len(have)} of {n}")
    return [to_record(c) for c in selected], [to_record(c) for c in spares], short


def _allocate(sizes: dict, n: int) -> dict:
    """n split over groups in proportion to their sizes (largest remainder, ties by key)."""
    total = sum(sizes.values())
    ideal = {k: n * v / total for k, v in sizes.items()}
    take = {k: min(sizes[k], int(x)) for k, x in ideal.items()}
    for k in sorted(ideal, key=lambda k: (-(ideal[k] - take[k]), str(k))):
        if sum(take.values()) >= n:
            break
        if take[k] < sizes[k]:
            take[k] += 1
    return take


def stratified_sample(records: Sequence[dict], n: int, seed: int = 0, lang_shares: dict[str, float] | None = None) -> list[dict]:
    """n records: split by language in proportion first, then within each language over
    (case, noisy) in proportion, so the language mix is exact even for small n."""
    rng = random.Random(seed)
    by_lang: dict[str, dict[tuple, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        lang, case, noisy = meta(r)
        by_lang[lang][(case, noisy)].append(r)
    lang_sizes = {lang: sum(map(len, g.values())) for lang, g in by_lang.items()}
    lang_take = _allocate(lang_shares or lang_sizes, n)
    for lang in lang_take:  # targets may ask for more than a language has
        lang_take[lang] = min(lang_take[lang], lang_sizes.get(lang, 0))
    if sum(lang_take.values()) < n:
        raise ValueError(f"not enough records per language for {n}: have {lang_sizes}")
    out = []
    for lang in sorted(by_lang):
        groups = by_lang[lang]
        take = _allocate({k: len(v) for k, v in groups.items()}, lang_take[lang])
        for k in sorted(groups, key=str):
            g = sorted(groups[k], key=lambda r: r["id"])
            rng.shuffle(g)
            out += g[: take[k]]
    return sorted(out, key=lambda r: r["id"])


def review_doc(records: Sequence[dict]) -> dict:
    items = []
    for r in records:
        lang, case, noisy = meta(r)
        items.append({
            "id": r["id"], "language": lang, "case": case, "noisy": noisy,
            "agreement": (_AGREEMENT.search(r.get("note") or "") or [None, "agree"])[1], "transcript": r["transcript"],
            "label": r["label"]["action_items"], "review": {"verdict": None, "label": None, "comment": ""},
        })
    return {"how_to": REVIEW_HOW_TO, "items": items}


def review_markdown(doc: dict) -> str:
    out = ["# Review: synthetic examples", "", *[f"- {h}" for h in doc["how_to"]], ""]
    for it in doc["items"]:
        flag = " · relabel agreed on owners/deadlines only: check the task wording" if it.get("agreement") == "agree_owner_deadline" else ""
        out += [f"## {it['id']} · {it['language']} · {it['case']}{' · noisy' if it['noisy'] else ''}{flag}", "", "```text", it["transcript"], "```", ""]
        if not it["label"]:
            out.append("_No action items._")
        for a in it["label"]:
            owner = ", ".join(a["owner"]) or "—"
            out.append(f"- **{a['task']}** · owner: {owner} · deadline: {a['deadline'] or '—'}")
        out.append("")
    return "\n".join(out)


def write_selection(candidates_path: str | Path, data_dir: str | Path = "data", total: int = TOTAL, n_review: int = REVIEW_COUNT, seed: int = 0) -> list[str]:
    data = Path(data_dir)
    selected, spares, short = select(read_jsonl(candidates_path), total, seed)
    _write_jsonl(data / "selected.jsonl", selected)
    _write_jsonl(data / "spares.jsonl", spares)
    doc = review_doc(stratified_sample(selected, min(n_review, len(selected)), seed))
    (data / "review").mkdir(parents=True, exist_ok=True)
    (data / "review" / "review.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (data / "review" / "review.md").write_text(review_markdown(doc), encoding="utf-8")
    return short


# --------------------------------------------------------------------------- finalize


def apply_review(doc: dict, selected: Sequence[dict]) -> tuple[dict[str, dict], set[str], set[str], list[str]]:
    """Returns (records by id after fixes, reviewed ids kept, dropped ids, errors)."""
    by_id = {r["id"]: dict(r) for r in selected}
    kept, dropped, errors = set(), set(), []
    for it in doc["items"]:
        rid, rv = it["id"], it.get("review") or {}
        if rid not in by_id:
            errors.append(f"{rid}: not in selected.jsonl")
            continue
        verdict = rv.get("verdict")
        if verdict not in VERDICTS:
            errors.append(f"{rid}: verdict must be one of {VERDICTS}, got {verdict!r}")
            continue
        if verdict == "drop":
            dropped.add(rid)
            continue
        if verdict == "fix":
            fixed = rv.get("label")
            errs = checks.items_errors(fixed) or checks.grounding_errors(by_id[rid]["transcript"], fixed)
            if errs:
                errors += [f"{rid}: {e}" for e in errs]
                continue
            by_id[rid]["label"] = {"action_items": fixed}
        kept.add(rid)
    return by_id, kept, dropped, errors


def finalize(data_dir: str | Path = "data", ref: checks.Reference | None = None, n_val: int = VAL_COUNT, seed: int = 0) -> dict:
    data = Path(data_dir)
    selected = read_jsonl(data / "selected.jsonl")
    spares = read_jsonl(data / "spares.jsonl") if (data / "spares.jsonl").exists() else []
    doc = json.loads((data / "review" / "review.json").read_text(encoding="utf-8"))
    by_id, kept, dropped, errors = apply_review(doc, selected)
    if errors:
        raise ValueError("review file has problems:\n  " + "\n  ".join(errors))

    # Replace each dropped example with an unreviewed spare from the same cell.
    spare_cells: dict[tuple, list[dict]] = defaultdict(list)
    for s in spares:
        spare_cells[meta(s)].append(s)
    final = [by_id[r["id"]] for r in selected if r["id"] not in dropped]
    unfilled = []
    for rid in sorted(dropped):
        cell = meta(by_id[rid])
        if spare_cells[cell]:
            final.append(spare_cells[cell].pop(0))
        else:
            unfilled.append(f"{rid} ({'/'.join(map(str, cell))})")

    problems = []
    for r in final:
        items = r["label"]["action_items"]
        errs = checks.record_errors(r) + checks.grounding_errors(r["transcript"], items)
        errs += checks.task_language_errors(r["transcript"], r["language"], items)
        errs += checks.narration_errors(r["transcript"]) + checks.public_figure_errors(r["transcript"])
        if ref is not None:
            errs += checks.leak_errors(r["transcript"], ref)
        problems += [f"{r['id']}: {e}" for e in errs]
    dup = checks.near_duplicates((r["id"], r["transcript"]) for r in final)
    problems += [f"{a}: near-duplicate of {b}" for a, b in dup.items()]
    if len({r["id"] for r in final}) != len(final):
        problems.append("duplicate ids")
    if problems:
        raise ValueError("final checks failed:\n  " + "\n  ".join(problems))

    reviewed = [r for r in final if r["id"] in kept]
    val = _val_split(reviewed, n_val, seed)
    val_ids = {r["id"] for r in val}
    train = sorted((r for r in final if r["id"] not in val_ids), key=lambda r: r["id"])
    _write_jsonl(data / "train.jsonl", train)
    _write_jsonl(data / "val.jsonl", val)
    stats = {
        "train": len(train), "val": len(val), "reviewed_kept": len(kept), "reviewed_dropped": len(dropped),
        "reviewed_fixed": sum(1 for it in doc["items"] if (it.get("review") or {}).get("verdict") == "fix"),
        "unfilled_drops": unfilled, "leak_check": ref is not None,
        "by_language": dict(Counter(r["language"] for r in final)),
        "by_case": dict(Counter(meta(r)[1] for r in final)),
        "noisy": sum(meta(r)[2] for r in final),
    }
    (data / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return stats


def _val_split(reviewed: Sequence[dict], n: int, seed: int) -> list[dict]:
    if len(reviewed) < n:
        raise ValueError(f"only {len(reviewed)} reviewed examples kept; val needs {n}")
    return stratified_sample(reviewed, n, seed, lang_shares=dict(LANGUAGE_COUNTS))
