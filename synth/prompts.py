"""Prompt building. The texts live in prompts/; this module only fills them in."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .plan import Slot

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

# Tasks are written in the conversation's language (LABELING.md, "Task language"); deadlines stay
# exactly as spoken. Change this, LABELING.md and tests/test_synth.py together.
TASK_LANGUAGE_RULE = (
    "Write each task in the language of the conversation: Turkish tasks for a Turkish meeting, English "
    "tasks for an English meeting. In a meeting that mixes Turkish and English, write each task in the "
    "language of the sentence where that task was said (or given and accepted). Never translate the "
    "deadline: keep it in the words and the language that were spoken."
)

LANGUAGE_INSTRUCTIONS = {
    "tr": "Turkish, as spoken in a Turkish office (English tech/business words are fine where Turkish people use them: deploy, PR, toplantı linki, deadline).",
    "en": "English (the speakers may have Turkish names; an international or Turkish team talking English). Tasks in the label are in English.",
    "mixed": "Turkish and English mixed (code-switching): some turns in English, some in Turkish, and some sentences switch in the middle. Each task in the label is in the language of the sentence where it was said; when there are tasks, have at least one said in English and, if there are several, one said in Turkish.",
}

ITEM_SCHEMA = {
    "type": "object",
    "properties": {
        "task": {"type": "string"},
        "owner": {"type": "array", "items": {"type": "string"}},
        "deadline": {"type": ["string", "null"]},
    },
    "required": ["task", "owner", "deadline"],
    "additionalProperties": False,
}
LABEL_SCHEMA = {
    "type": "object",
    "properties": {"action_items": {"type": "array", "items": ITEM_SCHEMA}},
    "required": ["action_items"],
    "additionalProperties": False,
}
GENERATE_SCHEMA = {
    "type": "object",
    "properties": {"transcript": {"type": "string"}, "label": LABEL_SCHEMA},
    "required": ["transcript", "label"],
    "additionalProperties": False,
}


def _read(name: str) -> str:
    return (PROMPTS_DIR / name).read_text(encoding="utf-8")


def case_descriptions() -> dict[str, str]:
    return json.loads(_read("cases.json"))


def generate_messages(slot: Slot) -> list[dict]:
    system = _read("generate_system.txt").format(task_language_rule=TASK_LANGUAGE_RULE)
    user = _read("generate_user.txt").format(
        sector=slot.sector,
        n_speakers=len(slot.speakers),
        speakers=", ".join(slot.speakers),
        n_lines=slot.n_lines,
        language_instruction=LANGUAGE_INSTRUCTIONS[slot.language],
        case_description=case_descriptions()[slot.case],
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def label_messages(transcript: str) -> list[dict]:
    system = _read("label_system.txt").format(task_language_rule=TASK_LANGUAGE_RULE)
    user = _read("label_user.txt").format(transcript=transcript)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def prompts_hash() -> str:
    h = hashlib.sha256()
    for f in sorted(PROMPTS_DIR.iterdir()):
        h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()[:12]
