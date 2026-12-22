"""Generate -> add noise -> relabel -> check, for every slot of a plan.

The model is behind a small `Backend` interface (synth/vllm_backend.py on Colab; a fake one in
the tests), so all the logic here runs and is tested on a CPU.

Per slot, the candidate record keeps everything needed to audit the decision: the slot, the raw
model answers, the final transcript, both labels, and `status` ("ok" or the first stage that
failed) with the reasons. candidates.jsonl is appended batch by batch, so a run that stops
(Colab disconnect) resumes where it stopped.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

from . import checks
from .noise import add_noise
from .plan import Slot
from .prompts import GENERATE_SCHEMA, LABEL_SCHEMA, generate_messages, label_messages
from .text import labels_agree

GEN_TEMPERATURE = 0.9
GEN_TOP_P = 0.95
GEN_MAX_TOKENS = 2048
LABEL_MAX_TOKENS = 1024


class Backend(Protocol):
    name: str

    def chat(
        self, conversations: Sequence[list[dict]], *, schema: dict, temperature: float, top_p: float,
        seeds: Sequence[int], max_tokens: int,
    ) -> list[tuple[str, str]]:
        """One (text, finish_reason) per conversation, in order."""
        ...


def _fail(rec: dict, stage: str, reasons: list[str]) -> dict:
    rec["status"], rec["reasons"] = stage, reasons
    return rec


def process_generation(slot: Slot, text: str, finish: str, ref: checks.Reference | None) -> dict:
    """Everything up to the relabel: parse, noise, code checks. status None = ready to relabel."""
    rec = {"slot": slot.as_json(), "generated_raw": text, "status": None, "reasons": []}
    if finish == "length":
        return _fail(rec, "gen_cut", ["generation hit max_tokens"])
    obj = checks.parse_json_object(text)
    if obj is None or not isinstance(obj.get("transcript"), str) or not isinstance(obj.get("label"), dict):
        return _fail(rec, "gen_json", ["answer is not the requested JSON"])
    items = obj["label"].get("action_items")
    errs = checks.items_errors(items)
    if errs:
        return _fail(rec, "gen_json", errs)
    commitments = obj.get("commitments")
    if not isinstance(commitments, list):
        return _fail(rec, "gen_json", ["answer has no commitments list"])
    rec["commitments"] = commitments
    rec["label"] = items
    # A transcript written on one line ("A: ... B: ...") is split on the planned speakers' turns.
    clean = checks.split_turns(obj["transcript"].strip(), slot.speakers)
    clean = "\n".join(line.strip() for line in clean.splitlines() if line.strip())
    rec["transcript_clean"] = clean
    errs = checks.transcript_errors(clean, slot)
    if errs:
        return _fail(rec, "transcript", errs)
    errs = checks.narration_errors(clean)
    if errs:
        return _fail(rec, "narration", errs)
    errs = checks.public_figure_errors(clean) + checks.owner_name_errors(items, slot.names)
    if errs:
        return _fail(rec, "names", errs)
    if commitments and not items:
        return _fail(rec, "commitments", [f"{len(commitments)} commitments listed but the label is empty"])
    transcript = add_noise(clean, items, slot.seed, slot.language) if slot.noisy else clean
    rec["transcript"] = transcript
    errs = checks.transcript_errors(transcript, slot)
    if errs:
        return _fail(rec, "transcript", errs)
    errs = checks.grounding_errors(transcript, items)
    if errs:
        return _fail(rec, "grounding", errs)
    errs = checks.task_language_errors(clean, slot.language, items)
    if errs:
        return _fail(rec, "task_language", errs)
    errs = checks.case_errors(slot.case, items)
    if errs:
        return _fail(rec, "case", errs)
    if ref is not None:
        errs = checks.leak_errors(transcript, ref)
        if errs:
            return _fail(rec, "leak", errs)
    return rec


def process_relabel(rec: dict, text: str, finish: str) -> dict:
    rec["relabel_raw"] = text
    if finish == "length":
        return _fail(rec, "relabel_cut", ["relabel hit max_tokens"])
    obj = checks.parse_json_object(text)
    items = obj.get("action_items") if obj else None
    if items is None or checks.items_errors(items):
        return _fail(rec, "relabel_json", ["relabel is not valid JSON for the label schema"])
    rec["relabel"] = items
    ok, why = labels_agree(rec["label"], items)
    if not ok:
        return _fail(rec, "disagree", [why])
    # The generator's label is kept either way; "agreement" says how the relabel agreed
    # ("agree" or "agree_owner_deadline": same owners and deadlines, other task wording).
    rec["agreement"] = why
    rec["status"], rec["reasons"] = "ok", []
    return rec


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(line)["slot"]["id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def run(
    slots: Sequence[Slot], backend: Backend, out_path: str | Path, ref: checks.Reference | None,
    batch_size: int = 64, log: Callable[[str], None] = print,
) -> Counter:
    """Process every slot not yet in out_path; returns the status counts of this call."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    skip = done_ids(out)
    todo = [s for s in slots if s.id not in skip]
    log(f"{len(slots)} slots, {len(skip)} already done, {len(todo)} to run (backend: {backend.name})")
    if ref is None:
        log("WARNING: no MeetMind reference loaded: the leak check is OFF (allowed only for a trial run)")
    stats: Counter = Counter()
    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        t0 = time.time()
        gens = backend.chat(
            [generate_messages(s) for s in batch], schema=GENERATE_SCHEMA, temperature=GEN_TEMPERATURE,
            top_p=GEN_TOP_P, seeds=[s.seed for s in batch], max_tokens=GEN_MAX_TOKENS,
        )
        recs = [process_generation(s, text, fin, ref) for s, (text, fin) in zip(batch, gens)]
        pending = [r for r in recs if r["status"] is None]
        if pending:
            labels = backend.chat(
                [label_messages(r["transcript"]) for r in pending], schema=LABEL_SCHEMA, temperature=0.0,
                top_p=1.0, seeds=[0] * len(pending), max_tokens=LABEL_MAX_TOKENS,
            )
            for r, (text, fin) in zip(pending, labels):
                process_relabel(r, text, fin)
        with out.open("a", encoding="utf-8") as f:
            for r in recs:
                r["generator"] = backend.name
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        batch_stats = Counter(r["status"] for r in recs)
        stats.update(batch_stats)
        log(f"  {start + len(batch)}/{len(todo)} in {time.time() - t0:.0f}s: {dict(batch_stats)}")
    return stats


def load_candidates(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
