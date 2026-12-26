"""Command line:

    python -m synth plan      [--trial N] [--out data/work/plan.jsonl]
    python -m synth generate  --meetmind PATH [--plan data/work/plan.jsonl] [--model ...] [--max-num-seqs N]   (GPU)
    python -m synth select    [--candidates data/work/candidates.jsonl]
    python -m synth finalize  --meetmind PATH
    python -m synth report    [--candidates data/work/candidates.jsonl]

--meetmind is a MeetMind checkout (or its eval/llm folder). It is required for generate and
finalize, so the pilot/test leak check cannot be skipped by accident; only a trial plan may run
without it (--no-leak-check).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from . import checks, dataset, pipeline
from .plan import Slot, make_plan, trial_plan

WORK = Path("data/work")


def _ref(args) -> checks.Reference | None:
    if args.meetmind:
        ref = checks.load_reference(args.meetmind)
        print(f"leak check: {ref.size} MeetMind conversations from {len(ref.files)} files")
        return ref
    return None


def cmd_plan(args) -> int:
    slots = trial_plan(args.trial) if args.trial else make_plan()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(s.as_json(), ensure_ascii=False) + "\n" for s in slots), encoding="utf-8")
    print(f"{len(slots)} slots -> {out}")
    print(dict(Counter((s.language, s.case) for s in slots)))
    return 0


def cmd_generate(args) -> int:
    slots = [Slot.from_json(d) for d in dataset.read_jsonl(args.plan)]
    trial = all(s.id.startswith("trial-") for s in slots)
    if not args.meetmind and not (trial and args.no_leak_check):
        sys.exit("--meetmind is required (only a trial plan may run with --no-leak-check)")
    ref = _ref(args)
    from .vllm_backend import VLLMBackend

    backend = VLLMBackend(args.model, max_num_seqs=args.max_num_seqs)
    print(f"model {backend.name}, max_num_seqs {backend.max_num_seqs}")
    stats = pipeline.run(slots, backend, args.candidates, ref, batch_size=args.batch_size)
    print(dict(stats))
    return 0


def cmd_report(args) -> int:
    cands = pipeline.load_candidates(args.candidates)
    status = Counter(c["status"] for c in cands)
    print(f"{len(cands)} candidates: {dict(status)}")
    ok, dup = dataset.passing(cands)
    print(f"passing after near-duplicate removal: {len(ok)} ({len(dup)} duplicates)")
    by_cell = Counter((c["slot"]["language"], c["slot"]["case"]) for c in ok)
    for k in sorted(by_cell):
        print(f"  {k[0]:5} {k[1]:18} {by_cell[k]}")
    reasons = Counter(c["reasons"][0].split(":")[0] for c in cands if c["status"] not in ("ok",) and c["reasons"])
    print("top failure reasons:", reasons.most_common(8))
    return 0


def cmd_select(args) -> int:
    short = dataset.write_selection(args.candidates, args.data, total=args.total, n_review=args.review)
    print(f"wrote {args.data}/selected.jsonl, spares.jsonl, review/review.json, review/review.md")
    if short:
        print("SHORTFALL (generate more slots for these cells, then select again):")
        for s in short:
            print("  " + s)
        return 1
    return 0


def cmd_finalize(args) -> int:
    if not args.meetmind:
        sys.exit("--meetmind is required: the final files are checked against MeetMind pilot/test")
    stats = dataset.finalize(args.data, _ref(args))
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 1 if stats["unfilled_drops"] else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m synth")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("plan")
    a.add_argument("--trial", type=int, default=0, help="a small plan of N slots covering every case")
    a.add_argument("--out", default=str(WORK / "plan.jsonl"))
    a.set_defaults(func=cmd_plan)

    a = sub.add_parser("generate")
    a.add_argument("--plan", default=str(WORK / "plan.jsonl"))
    a.add_argument("--candidates", default=str(WORK / "candidates.jsonl"))
    a.add_argument("--meetmind")
    a.add_argument("--no-leak-check", action="store_true")
    a.add_argument("--model", default=None, help="default: Qwen3.8-27B, FP8 below 75 GB of VRAM")
    a.add_argument("--batch-size", type=int, default=64)
    a.add_argument(
        "--max-num-seqs", type=int, default=None,
        help="sequences vLLM runs at once (default: $SYNTH_MAX_NUM_SEQS, else 32, which starts on a 40 GB A100)",
    )
    a.set_defaults(func=cmd_generate)

    a = sub.add_parser("report")
    a.add_argument("--candidates", default=str(WORK / "candidates.jsonl"))
    a.set_defaults(func=cmd_report)

    a = sub.add_parser("select")
    a.add_argument("--candidates", default=str(WORK / "candidates.jsonl"))
    a.add_argument("--data", default="data")
    a.add_argument("--total", type=int, default=500)
    a.add_argument("--review", type=int, default=150)
    a.set_defaults(func=cmd_select)

    a = sub.add_parser("finalize")
    a.add_argument("--data", default="data")
    a.add_argument("--meetmind")
    a.set_defaults(func=cmd_finalize)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
