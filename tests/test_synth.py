"""CPU tests for the synthetic data pipeline (standard library only):

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from synth import checks, dataset, pipeline
from synth.noise import add_noise
from synth.plan import CASE_SHARES, LANGUAGE_COUNTS, Slot, make_plan, noisy_quota, quotas, trial_plan
from synth.prompts import TASK_LANGUAGE_RULE, generate_messages, label_messages
from synth.text import labels_agree, same_deadline, same_owner, similarity, token_match, weekday


def item(task, owner=(), deadline=None):
    return {"task": task, "owner": list(owner), "deadline": deadline}


class TextTest(unittest.TestCase):
    def test_suffixes_weekdays_negation(self):
        self.assertTrue(token_match("rapor", "raporu"))
        self.assertTrue(token_match("hazırlamak", "hazırlasın"))
        self.assertTrue(token_match("cuma", "cumaya"))
        self.assertFalse(token_match("cuma", "cumartesi"))
        self.assertFalse(token_match("pazar", "pazarlama"))
        self.assertFalse(token_match("göndermemek", "göndermek"))
        self.assertEqual(weekday("pazartesiden"), "pazartesi")

    def test_similarity_example_from_meetmind_readme(self):
        self.assertAlmostEqual(similarity("Sunum slaytlarını hazırlamak", "slaytları hazırla"), 0.8)

    def test_owner_and_deadline(self):
        self.assertTrue(same_owner(["Ayşe"], ["Ayşe Kaya"]))
        self.assertTrue(same_owner(["Can", "Nur"], ["Nur", "Can"]))
        self.assertFalse(same_owner(["Can"], []))
        self.assertTrue(same_deadline("cuma", "cuma gününe kadar"))
        self.assertTrue(same_deadline(None, None))
        self.assertFalse(same_deadline("toplantıdan önce", "toplantıdan sonra"))
        self.assertFalse(same_deadline("haftaya", "gelecek hafta"))

    def test_labels_agree(self):
        a = [item("teklifi müşteriye göndermek", ["Selim"], "salı"), item("yazıcıyı tamir ettirmek", [], "ay sonu")]
        b = [item("Yazıcının tamir ettirilmesi", [], "ay sonuna kadar"), item("Teklifi Selim müşteriye göndersin", ["Selim"], "salı")]
        self.assertTrue(labels_agree(a, b)[0])
        self.assertTrue(labels_agree([], [])[0])
        self.assertFalse(labels_agree(a, b[:1])[0])
        self.assertFalse(labels_agree([item("teklifi göndermek", ["Selim"])], [item("teklifi göndermek", ["Ali"])])[0])
        self.assertFalse(labels_agree([item("teklifi göndermek", [], "salı")], [item("teklifi göndermek", [], None)])[0])


class PlanTest(unittest.TestCase):
    def test_quota_marginals(self):
        q = quotas()
        self.assertEqual(sum(q.values()), 500)
        for lang, n in LANGUAGE_COUNTS.items():
            self.assertEqual(sum(v for (l, _), v in q.items() if l == lang), n)
        for case, share in CASE_SHARES.items():
            self.assertEqual(sum(v for (_, c), v in q.items() if c == case), round(500 * share))
        self.assertEqual(sum(noisy_quota(v) for v in q.values()), 100)

    def test_plan_is_deterministic_and_valid(self):
        p1, p2 = make_plan(), make_plan()
        self.assertEqual(p1, p2)
        self.assertEqual(len({s.id for s in p1}), len(p1))
        for s in p1:
            self.assertTrue(2 <= len(s.speakers) <= 4 and len(set(s.speakers)) == len(s.speakers))
            self.assertTrue(max(3, len(s.speakers)) <= s.n_lines <= 12)
        self.assertEqual(Slot.from_json(json.loads(json.dumps(p1[0].as_json()))), p1[0])

    def test_trial_covers_every_case_and_language(self):
        t = trial_plan(20)
        self.assertEqual(len(t), 20)
        self.assertEqual({s.case for s in t}, set(CASE_SHARES))
        self.assertEqual({s.language for s in t}, set(LANGUAGE_COUNTS))
        self.assertTrue(any(s.noisy for s in t))

    def test_prompts_fill(self):
        msgs = generate_messages(trial_plan(1)[0])
        self.assertNotIn("{", msgs[1]["content"].replace("{\"", ""))
        self.assertIn('{"action_items": []}', msgs[0]["content"])
        self.assertIn("Transkript:\nA: b", label_messages("A: b")[1]["content"])

    def test_task_language_rule_in_both_prompts(self):
        for msgs in (generate_messages(trial_plan(1)[0]), label_messages("A: b")):
            system = msgs[0]["content"]
            self.assertIn(TASK_LANGUAGE_RULE, system)
            self.assertNotIn("in Turkish even", system)
            self.assertIn("never translat", system.lower())
        en = next(s for s in trial_plan(20) if s.language == "en")
        mixed = next(s for s in trial_plan(20) if s.language == "mixed")
        self.assertIn("Tasks in the label are in English", generate_messages(en)[1]["content"])
        self.assertIn("language of the sentence where it was said", generate_messages(mixed)[1]["content"])


TRANSCRIPT = (
    "Elif Kaya: Depo sayımının raporunu kim hazırlayacak?\n"
    "Burak: Ben hazırlarım, perşembeye kadar Elif'e gönderirim.\n"
    "Elif Kaya: Tamam. Kargo firmasıyla da görüşmek lazım.\n"
    "Burak: Evet, haftaya mutlaka konuşulmalı."
)
LABEL = [item("depo sayımının raporunu hazırlamak", ["Burak"], "perşembe"), item("kargo firmasıyla görüşmek", [], "haftaya")]


class ChecksTest(unittest.TestCase):
    def test_grounding(self):
        self.assertEqual(checks.grounding_errors(TRANSCRIPT, LABEL), [])
        self.assertTrue(checks.grounding_errors(TRANSCRIPT, [item("x", ["Selim"])]))
        self.assertTrue(checks.grounding_errors(TRANSCRIPT, [item("x", ["Burak"], "cuma")]))
        self.assertEqual(checks.grounding_errors("Can: Can'a soralım.\nNur: ok.\nCan: tamam", [item("x", ["Can"])]), [])

    def test_transcript_and_case(self):
        self.assertEqual(checks.transcript_errors(TRANSCRIPT), [])
        self.assertTrue(checks.transcript_errors("A: x\nA: y\nA: z"))  # one speaker
        self.assertTrue(checks.transcript_errors("A: x\nno speaker here\nB: z"))
        self.assertTrue(checks.case_errors("no_tasks", LABEL))
        self.assertEqual(checks.case_errors("unowned", LABEL), [])
        self.assertTrue(checks.case_errors("shared", LABEL))

    def test_record_format(self):
        rec = {"id": "x", "transcript": TRANSCRIPT, "language": "tr", "unsure": False, "note": "", "label": {"action_items": LABEL}}
        self.assertEqual(checks.record_errors(rec), [])
        self.assertTrue(checks.record_errors({**rec, "extra": 1}))
        self.assertTrue(checks.record_errors({**rec, "label": {"action_items": [{"task": "x", "owner": "Ali", "deadline": None}]}}))

    def test_parse_json_object(self):
        self.assertEqual(checks.parse_json_object('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(checks.parse_json_object('<think>hm</think>{"a": 1}'), {"a": 1})
        self.assertIsNone(checks.parse_json_object("no json"))

    def test_leak_and_duplicates(self):
        with tempfile.TemporaryDirectory() as d:
            pilot = Path(d, "eval/llm/pilot")
            pilot.mkdir(parents=True)
            pilot.joinpath("gold.jsonl").write_text(json.dumps({"id": "p", "transcript": TRANSCRIPT}) + "\n", encoding="utf-8")
            ref = checks.load_reference(d)
            self.assertEqual(ref.size, 1)
            self.assertTrue(checks.leak_errors(TRANSCRIPT, ref))
            self.assertTrue(checks.leak_errors(TRANSCRIPT.lower().replace(",", ""), ref))  # same after normalising
            reworded = TRANSCRIPT.replace("Burak", "Selin").replace("perşembeye", "cumaya")
            self.assertTrue(checks.leak_errors(reworded, ref))  # near copy
            other = "Ali: Yeni logo için üç taslak lazım.\nNur: Cumartesi ajansla buluşuyorum, sorarım.\nAli: Süper."
            self.assertEqual(checks.leak_errors(other, ref), [])
            self.assertFalse(any(TRANSCRIPT[:20] in e for e in checks.leak_errors(TRANSCRIPT, ref)))  # never quoted
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                checks.load_reference(d)  # a wrong path must not switch the check off
        dup = checks.near_duplicates([("a", TRANSCRIPT), ("b", TRANSCRIPT.replace("Burak", "Burak Bey")), ("c", other)])
        self.assertEqual(dup, {"b": "a"})


class TaskLanguageTest(unittest.TestCase):
    def test_guess_language(self):
        for t in ["send the invoice to the client", "review the PR", "order new laptops", "update the regular report"]:
            self.assertEqual(checks.guess_language(t), "en", t)
        for t in ["sunum slaytlarını hazırlamak", "PR'ı review etmek", "müşteriyi aramak", "teklifi göndermek"]:
            self.assertEqual(checks.guess_language(t), "tr", t)
        self.assertIsNone(checks.guess_language("prepare slides"))  # too little to tell: never fails

    def test_conversation_language(self):
        en = "Selin: Kaan, can you send the invoice to the client today?\nKaan: Sure, I will send it."
        ok = [item("send the invoice to the client", ["Kaan"], "today")]
        self.assertEqual(checks.task_language_errors(en, "en", ok), [])
        self.assertTrue(checks.task_language_errors(en, "en", [item("faturayı müşteriye göndermek", ["Kaan"], "today")]))
        self.assertEqual(checks.task_language_errors(TRANSCRIPT, "tr", LABEL), [])
        self.assertTrue(checks.task_language_errors(TRANSCRIPT, "tr", [item("prepare the stock count report", ["Burak"], "perşembe")]))

    def test_mixed_uses_the_sentence_language(self):
        mixed = (
            "Selin: Kaan, can you send the invoice to the client today?\n"
            "Kaan: Sure. Ben de yarın sözleşmeyi Murat'a ileteceğim."
        )
        label = [item("send the invoice to the client", ["Kaan"], "today"), item("sözleşmeyi Murat'a iletmek", ["Kaan"], "yarın")]
        self.assertEqual(checks.task_language_errors(mixed, "mixed", label), [])
        self.assertEqual(checks.grounding_errors(mixed, label), [])
        swapped = [item("faturayı müşteriye göndermek", ["Kaan"], "today"), item("forward the contract to Murat", ["Kaan"], "yarın")]
        self.assertEqual(len(checks.task_language_errors(mixed, "mixed", swapped)), 2)

    def test_deadline_kept_as_spoken_in_any_language(self):
        t = "Ece: Raporu end of day göndereceğim.\nCan: Tamam."
        lab = [item("raporu göndermek", ["Ece"], "end of day")]
        self.assertEqual(checks.task_language_errors(t, "mixed", lab), [])
        self.assertEqual(checks.grounding_errors(t, lab), [])
        self.assertTrue(checks.grounding_errors(t, [item("raporu göndermek", ["Ece"], "gün sonu")]))  # translated


class NoiseTest(unittest.TestCase):
    def test_noise_keeps_labels_checkable(self):
        for seed in range(50):
            noisy = add_noise(TRANSCRIPT, LABEL, seed, "tr")
            self.assertEqual(checks.grounding_errors(noisy, LABEL), [], noisy)
            self.assertEqual(checks.transcript_errors(noisy), [])
            body = " ".join(line.split(": ", 1)[1] for line in noisy.splitlines())
            self.assertEqual(body, body.lower())
            self.assertFalse(any(ch in body for ch in ".,?!'"))
        self.assertTrue(noisy.startswith("Elif Kaya: "))  # speaker labels untouched
        self.assertEqual(add_noise(TRANSCRIPT, LABEL, 7, "tr"), add_noise(TRANSCRIPT, LABEL, 7, "tr"))


# --------------------------------------------------------------------------- end to end, fake model

WORDS = (
    "fatura sözleşme tedarik müşteri teklif bütçe sunum rapor tablo sistem kayıt ekip proje stok sipariş kampanya "
    "denetim eğitim bakım arıza sevkiyat ödeme tahsilat ihale belge onay planlama tasarım test sürüm lisans kurulum"
).split()


EN_WORDS = "invoice contract budget roadmap backlog dashboard vendor audit report schedule pricing release".split()


class FakeBackend:
    """Writes a valid conversation per slot; relabels by echoing the generated label, except for
    slots whose seed is divisible by 7, where it drops the owner (a disagreement)."""

    name = "fake"

    def __init__(self):
        self.labels = {}

    def chat(self, conversations, *, schema, temperature, top_p, seeds, max_tokens):
        out = []
        for conv, seed in zip(conversations, seeds):
            user = conv[-1]["content"]
            if user.startswith("Transkript:"):
                label, disagree = self.labels[self._key(user.split("\n", 1)[1])]
                if disagree:
                    label = label[:-1] if label else [item("fazladan iş yapmak", [], None)]
                out.append((json.dumps({"action_items": label}, ensure_ascii=False), "stop"))
                continue
            speakers = [s.strip() for s in user.split("Speakers (")[1].split(": ", 1)[1].split("\n")[0].split(",")]
            n_lines = int(user.split("exactly ")[1].split(" ")[0])
            case = next(c for c in CASE_SHARES if c.replace("_", " ") in self._case_hint(user))
            rng = random.Random(seed)
            lines = [f"{speakers[i % len(speakers)]}: {' '.join(rng.sample(WORDS, 6))}." for i in range(n_lines)]
            a, b = speakers[0], speakers[1]
            label = []
            english = "Language: English" in user or "Language: Turkish and English mixed" in user
            if case != "no_tasks" and english:
                obj = " ".join(rng.sample(EN_WORDS, 3))
                lines[0] = f"{a}: I will check the {obj} for the team by Friday."
                label.append(item(f"check the {obj} for the team", [a], "Friday"))
            elif case != "no_tasks":
                lines[0] = f"{a}: {' '.join(rng.sample(WORDS, 4))} işini ben yaparım, cuma teslim ederim."
                label.append(item(lines[0].split(": ")[1].split(" işini")[0] + " işini yapmak", [a], "cuma"))
            if case == "shared" and english:
                label.append(item("review the pricing together", [a, b], None))
                lines[-1] = f"{b}: {a} and I will review the pricing together."
            elif case == "shared":
                label.append(item("ortak kontrol yapmak", [a, b], None))
                lines[-1] = f"{b}: Ortak kontrolü {a} ile beraber yaparız."
            if case == "unowned" and english:
                label.append(item("clean up the archive", [], None))
                lines[-1] = f"{b}: Someone has to clean up the archive, that is a must."
            elif case == "unowned":
                label.append(item("arşivi temizlemek", [], None))
                lines[-1] = f"{b}: Arşivi temizlemek lazım, evet şart."
            transcript = "\n".join(lines)
            self._remember(transcript, label, seed)
            commitments = [{"line": 1, "who": x["owner"], "what": x["task"]} for x in label]
            answer = {"transcript": transcript, "commitments": commitments, "label": {"action_items": label}}
            out.append((json.dumps(answer, ensure_ascii=False), "stop"))
        return out

    def _remember(self, transcript, label, seed):
        self.labels[self._key(transcript)] = (label, seed % 7 == 0)

    @staticmethod
    def _key(transcript):
        # speaker labels survive the noise, so they identify the conversation for the relabel
        return tuple(line.split(":", 1)[0] for line in transcript.strip().splitlines())

    @staticmethod
    def _case_hint(user):
        hints = {
            "One to three clear": "simple", "turned down": "rejected proposal", "no action item at all": "no tasks",
            "deadline or owner changes": "changed", "owned jointly": "shared", "nobody names a person": "unowned",
        }
        return next(v for k, v in hints.items() if k in user)


class PipelineTest(unittest.TestCase):
    def test_end_to_end_with_fake_model(self):
        slots = make_plan(oversample=1.6, total=60, prefix="t")
        backend = FakeBackend()
        with tempfile.TemporaryDirectory() as d:
            cands = Path(d, "work/candidates.jsonl")
            stats = pipeline.run(slots, backend, cands, None, batch_size=16, log=lambda _: None)
            self.assertGreater(stats["ok"], 0)
            self.assertGreater(stats["disagree"], 0)
            # resuming does nothing
            again = pipeline.run(slots, backend, cands, None, log=lambda _: None)
            self.assertEqual(sum(again.values()), 0)

            cand = pipeline.load_candidates(cands)
            selected, spares, short = dataset.select(cand, total=40)
            self.assertFalse(any(c["status"] != "ok" for c in cand if c["slot"]["id"] in {r["id"] for r in selected}))
            for r in selected:
                self.assertEqual(checks.record_errors(r), [])
            self.assertEqual(short, [])
            self.assertEqual(len(selected), 40)
            self.assertEqual(sum(dataset.meta(r)[2] for r in selected), sum(noisy_quota(q) for q in quotas(40).values()))


class FinalizeTest(unittest.TestCase):
    def _records(self, n):
        rng = random.Random(1)
        q = quotas(n)
        recs, i = [], 0
        for (lang, case), k in sorted(q.items()):
            for j in range(k + 2):
                i += 1
                speaker = f"Kişi{i}"
                text = f"{speaker}: {' '.join(rng.sample(WORDS, 8))}, iş yapmak bende, başka iş de yaparım.\nNur: {' '.join(rng.sample(WORDS, 8))}.\n{speaker}: tamam."
                task = "do the work" if lang == "en" else "iş yapmak"
                label = [] if case == "no_tasks" else [item(task, [speaker], None)]
                recs.append({"id": f"r{i:04d}", "transcript": text, "language": lang, "unsure": False,
                             "note": f"synthetic case={case} noisy={int(j % 5 == 0)} sector=x", "label": {"action_items": label}})
        return recs

    def test_review_and_finalize(self):
        recs = self._records(100)
        with tempfile.TemporaryDirectory() as d:
            data = Path(d)
            selected = recs[: len(recs) - 30]
            spares = recs[len(recs) - 30 :]
            dataset._write_jsonl(data / "selected.jsonl", selected)
            dataset._write_jsonl(data / "spares.jsonl", spares)
            doc = dataset.review_doc(dataset.stratified_sample(selected, 30))
            self.assertEqual(len(doc["items"]), 30)
            (data / "review").mkdir()
            path = data / "review" / "review.json"

            path.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaises(ValueError):  # verdicts missing
                dataset.finalize(data, n_val=10)

            for k, it in enumerate(doc["items"]):
                it["review"]["verdict"] = "drop" if k < 3 else "ok"
            fix = next(it for it in doc["items"][3:] if it["label"])
            new_task = "do the other work" if fix["language"] == "en" else "başka iş yapmak"
            fix["review"].update(verdict="fix", label=[item(new_task, fix["label"][0]["owner"], None)])
            path.write_text(json.dumps(doc), encoding="utf-8")
            stats = dataset.finalize(data, n_val=10)

            train = dataset.read_jsonl(data / "train.jsonl")
            val = dataset.read_jsonl(data / "val.jsonl")
            self.assertEqual(stats["val"], 10)
            self.assertEqual(len(train) + len(val), len(selected) - 3 + 3 - len(stats["unfilled_drops"]))
            reviewed_ok = {it["id"] for it in doc["items"][3:]}
            self.assertTrue({r["id"] for r in val} <= reviewed_ok)
            self.assertFalse({r["id"] for r in val} & {r["id"] for r in train})
            dropped = {it["id"] for it in doc["items"][:3]}
            self.assertFalse(dropped & {r["id"] for r in train + val})
            fixed = next(r for r in train + val if r["id"] == fix["id"])
            self.assertEqual(fixed["label"]["action_items"][0]["task"], new_task)
            self.assertEqual(Counter(r["language"] for r in val)["tr"], 7)

            fix["review"]["label"] = [item("x", ["Olmayan Kişi"], None)]  # owner not in transcript
            path.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaises(ValueError):
                dataset.finalize(data, n_val=10)


# --------------------------------------------------------------------------- trial fixes


def _slot(**kw):
    base = dict(id="x-0001", language="tr", case="simple", noisy=False, sector="lojistik", speakers=("Ayşe", "Kaan"),
                n_lines=3, full_names=False, seed=1, others=("Defne",))
    base.update(kw)
    return Slot(**base)


def _gen(transcript, label, commitments=None):
    if commitments is None:
        commitments = [{"line": 1, "who": x["owner"], "what": x["task"]} for x in label]
    return json.dumps({"transcript": transcript, "commitments": commitments, "label": {"action_items": label}}, ensure_ascii=False)


SIMPLE = "Ayşe: Kaan, sevkiyat listesini cumaya kadar hazırlar mısın?\nKaan: Olur, hazırlarım.\nAyşe: Süper."
SIMPLE_LABEL = [item("sevkiyat listesini hazırlamak", ["Kaan"], "cuma")]


class NarrationTest(unittest.TestCase):
    def test_narrating_lines_are_rejected(self):
        for line in [
            "Kimse almadı bu işi.", "Kimse söz almıyor.", "Bu öneri reddedildi, geçelim.", "Kimse üstlenmedi, sahipsiz kaldı.",
            "Nobody volunteers for this.", "No one took the task.", "The proposal was rejected.", "(sessizlik)", "*kimse cevap vermez*",
        ]:
            self.assertTrue(checks.narration_errors(f"Ayşe: {line}\nKaan: Tamam."), line)

    def test_natural_lines_pass(self):
        for line in [
            "Bu ay olmaz, bütçe yok.", "Bunu ben alırım, kimse merak etmesin.", "Sonra bakarız.", "Not this quarter.",
            "Kaan, sen bakar mısın?", "I'll take it.", "Saat 17:00'de gönderirim.",
        ]:
            self.assertEqual(checks.narration_errors(f"Ayşe: {line}\nKaan: Tamam."), [], line)

    def test_pipeline_drops_narration(self):
        t = "Ayşe: Arşivi düzenlemek lazım.\nKaan: Evet, şart.\nAyşe: Kimse almadı bu işi ama."
        rec = pipeline.process_generation(_slot(case="unowned"), _gen(t, [item("arşivi düzenlemek", [], None)]), "stop", None)
        self.assertEqual(rec["status"], "narration")

    def test_rule_in_generation_prompt(self):
        system = generate_messages(trial_plan(1)[0])[0]["content"]
        self.assertIn("kimse almadı bu işi", system)
        self.assertIn("Nobody narrates", system)


class CommitmentsTest(unittest.TestCase):
    def test_schema_and_prompt_ask_for_every_commitment(self):
        from synth.prompts import GENERATE_SCHEMA

        self.assertEqual(list(GENERATE_SCHEMA["properties"]), ["transcript", "commitments", "label"])
        self.assertIn("commitments", GENERATE_SCHEMA["required"])
        system = generate_messages(trial_plan(1)[0])[0]["content"]
        self.assertIn("Include commitments that the situation did not ask for", system)
        self.assertIn("Label every action item in the meeting", system)

    def test_missing_commitments_or_empty_label(self):
        no_list = json.dumps({"transcript": SIMPLE, "label": {"action_items": SIMPLE_LABEL}}, ensure_ascii=False)
        self.assertEqual(pipeline.process_generation(_slot(), no_list, "stop", None)["status"], "gen_json")
        listed = [{"line": 2, "who": ["Kaan"], "what": "liste"}]
        rec = pipeline.process_generation(_slot(case="rejected_proposal"), _gen(SIMPLE, [], listed), "stop", None)
        self.assertEqual(rec["status"], "commitments")
        ok = pipeline.process_generation(_slot(), _gen(SIMPLE, SIMPLE_LABEL), "stop", None)
        self.assertIsNone(ok["status"])  # ready to relabel
        self.assertEqual(ok["commitments"][0]["who"], ["Kaan"])


class NamesTest(unittest.TestCase):
    def test_plan_uses_only_the_fixed_list(self):
        from synth.names import EN_FULL_NAMES, TR_FULL_NAMES, first_name

        allowed = set(TR_FULL_NAMES) | set(EN_FULL_NAMES)
        allowed |= {first_name(n) for n in allowed}
        for s in make_plan() + trial_plan(20):
            self.assertTrue(set(s.names) <= allowed, s.names)
            self.assertEqual(len({first_name(n) for n in s.names}), len(s.names))  # distinct first names
            self.assertEqual(len(s.others), 2)
        self.assertNotIn("Emine Erdoğan", allowed)

    def test_public_figures_and_unplanned_owners(self):
        self.assertTrue(checks.public_figure_errors("Ayşe: Emine Erdoğan'ın konuşmasını izledin mi?\nKaan: Evet."))
        self.assertTrue(checks.public_figure_errors("Ayşe: Musk ne dedi?\nKaan: Bilmem."))
        self.assertEqual(checks.public_figure_errors("Ayşe: Gül, yıldırım gibi gel.\nKaan: Tamam."), [])  # ordinary words
        self.assertEqual(checks.owner_name_errors([item("x", ["Kaan"]), item("y", ["Defne"])], _slot().names), [])
        self.assertTrue(checks.owner_name_errors([item("x", ["Mehmet"])], _slot().names))
        t = "Ayşe: Mehmet halleder.\nKaan: Olur.\nAyşe: Tamam."
        rec = pipeline.process_generation(_slot(), _gen(t, [item("halletmek", ["Mehmet"], None)]), "stop", None)
        self.assertEqual(rec["status"], "names")

    def test_old_plan_files_still_load(self):
        d = _slot().as_json()
        del d["others"]
        self.assertEqual(Slot.from_json(d).others, ())


class LowercaseTest(unittest.TestCase):
    LABEL = [item("send the invoice", ["Isabel"], "Friday")]

    def test_english_uses_english_rules(self):
        t = "Isabel: I will send the invoice by Friday.\nTom: I think that's fine. I'll check it."
        for seed in range(20):
            noisy = add_noise(t, self.LABEL, seed, "en")
            body = " ".join(line.split(": ", 1)[1] for line in noisy.splitlines())
            self.assertNotIn("ı", body, noisy)
            self.assertEqual(checks.grounding_errors(noisy, self.LABEL), [])

    def test_turkish_uses_turkish_rules(self):
        noisy = add_noise("Ayşe: Irmak IŞIK bugün gelir.\nKaan: Tamam.", [], 3, "tr")
        self.assertIn("ırmak", noisy)

    def test_mixed_goes_by_clause(self):
        t = "Isabel: I will send the invoice by Friday, tamam mı?\nKaan: Tamam. I think saat 17:00 olur, Irmak da gelsin."
        noisy = add_noise(t, self.LABEL, 0, "mixed")
        self.assertIn("i will send", noisy)
        self.assertIn("i think", noisy)
        self.assertIn("ırmak", noisy)
        self.assertIn("17:00", noisy)  # times stay whole


class DeadlinePhraseTest(unittest.TestCase):
    def test_times_and_suffixes(self):
        t = "Ayşe: Raporu yarın saat 17:00'ye kadar atarsın değil mi?\nKaan: Atarım."
        self.assertEqual(checks.grounding_errors(t, [item("raporu atmak", ["Kaan"], "yarın saat 17:00")]), [])
        self.assertEqual(checks.grounding_errors(t, [item("raporu atmak", ["Kaan"], "yarın")]), [])
        self.assertTrue(checks.grounding_errors(t, [item("raporu atmak", ["Kaan"], "yarın saat 18:00")]))
        self.assertTrue(checks.grounding_errors(t, [item("raporu atmak", ["Kaan"], "saat 17:00 yarın")]))  # order counts
        t2 = "Ayşe: Toplantıdan önce bitir.\nKaan: Olur."
        self.assertEqual(checks.grounding_errors(t2, [item("bitirmek", ["Kaan"], "toplantıdan önce")]), [])
        self.assertTrue(checks.grounding_errors(t2, [item("bitirmek", ["Kaan"], "toplantıdan sonra")]))

    def test_bare_deadline_forms(self):
        en = "Ayşe: Can you send it by Friday?\nKaan: Sure, by the end of the day."
        self.assertEqual(checks.grounding_errors(en, [item("send it", ["Kaan"], "Friday")]), [])
        self.assertEqual(checks.grounding_errors(en, [item("send it", ["Kaan"], "end of the day")]), [])
        tr = "Ayşe: 20 Ocak'a kadar teslim et.\nKaan: Ay sonuna kadar da faturayı keserim."
        self.assertEqual(checks.grounding_errors(tr, [item("teslim etmek", ["Kaan"], "20 Ocak"), item("faturayı kesmek", ["Kaan"], "ay sonu")]), [])

    def test_noisy_time_still_found(self):
        t = "Ayşe: Raporu yarın saat 17:00'de gönder.\nKaan: Tamam, gönderirim."
        lab = [item("raporu göndermek", ["Kaan"], "yarın saat 17:00")]
        for seed in range(20):
            self.assertEqual(checks.grounding_errors(add_noise(t, lab, seed, "tr"), lab), [])


class SplitTurnsTest(unittest.TestCase):
    def test_one_line_transcript_is_split(self):
        one = "Ayşe: Kaan, sevkiyat listesini cumaya kadar hazırlar mısın? Kaan: Olur, hazırlarım. Ayşe: Süper."
        self.assertEqual(checks.split_turns(one, ["Ayşe", "Kaan"]), SIMPLE)
        rec = pipeline.process_generation(_slot(), _gen(one, SIMPLE_LABEL), "stop", None)
        self.assertIsNone(rec["status"])
        self.assertEqual(rec["transcript"], SIMPLE)

    def test_only_planned_names_split(self):
        t = "Ayşe Akyamaç: Not: saat 17:00. Kaan: Tamam.\nKaan: Ayşe Akyamaç: olur mu?"
        self.assertEqual(
            checks.split_turns(t, ["Ayşe Akyamaç", "Kaan"]).splitlines(),
            ["Ayşe Akyamaç: Not: saat 17:00.", "Kaan: Tamam.", "Kaan:", "Ayşe Akyamaç: olur mu?"],
        )

    def test_unsplittable_one_liner_is_rejected_before_relabel(self):
        rec = pipeline.process_generation(_slot(), _gen("Ayşe ve Kaan listeyi konuştu, Kaan hazırlayacak.", SIMPLE_LABEL), "stop", None)
        self.assertEqual(rec["status"], "transcript")
        self.assertNotIn("relabel_raw", rec)


class RelabelPromptTest(unittest.TestCase):
    def test_full_rules_and_examples(self):
        system = label_messages("A: b")[0]["content"]
        for must in [
            "infinitive", "-mek/-mak", "bare verb",  # task form
            '"cumaya kadar" -> "cuma"', '"by Friday" -> "Friday"', "toplantıdan önce",  # deadline without suffixes
            "keeps owner []",  # unowned
            "Saying that something needs doing does not make someone the owner",
            "only the final owner", "EXAMPLES (invented)", '"owner": ["Nil"]', '"owner": []',
        ]:
            self.assertIn(must, system)

    def test_generator_and_relabel_share_the_rules(self):
        from synth.prompts import rules

        self.assertIn(rules(), label_messages("A: b")[0]["content"])
        self.assertIn(rules(), generate_messages(trial_plan(1)[0])[0]["content"])

    def test_examples_are_invented(self):
        # no example may come from MeetMind's scored files: the leak check rejects copies
        from synth.prompts import rules

        lines = [l.split("->")[0] for l in rules().splitlines() if l[:2].strip(". ").isdigit()]
        self.assertEqual(len(lines), 7)


class AgreementTest(unittest.TestCase):
    GEN = [item("sevkiyat listesini hazırlamak", ["Kaan"], "cuma"), item("depoyu aramak", ["Ayşe"], None)]

    def test_owner_and_deadline_pairing_counts(self):
        other_words = [item("depo sorumlusuyla telefonda görüşmek", ["Ayşe"], None), item("prepare the shipping list", ["Kaan"], "cumaya kadar")]
        self.assertEqual(labels_agree(self.GEN, other_words), (True, "agree_owner_deadline"))
        self.assertEqual(labels_agree(self.GEN, self.GEN)[1], "agree")

    def test_no_deadline_pair_needs_a_shared_content_word(self):
        # no deadline on either side and nothing in common: not the same task
        no_shared = [item("sevkiyat listesini hazırlamak", ["Kaan"], "cuma"), item("Ayşe calls the warehouse", ["Ayşe"], None)]
        ok, why = labels_agree(self.GEN, no_shared)
        self.assertFalse(ok)
        self.assertIn("do not pair up", why)
        # one shared word, up to suffixes (depoyu = depo): agreement
        self.assertEqual(labels_agree(self.GEN, [self.GEN[0], item("depo sorumlusuyla görüşmek", ["Ayşe"], None)])[1], "agree_owner_deadline")
        # only function words in common ("the", "to") do not count
        a = [item("send the quote to the client", ["Tom"], None)]
        self.assertFalse(labels_agree(a, [item("book the room to start", ["Tom"], None)])[0])
        # English and Turkish lowercasing fold together: "Invoice" = "invoice"
        self.assertTrue(labels_agree([item("Invoice approval", ["Tom"], None)], [item("chase invoice sign-off", ["Tom"], None)])[0])
        # with a deadline, owner and deadline are enough evidence (no shared word needed)
        self.assertEqual(labels_agree([item("depoyu aramak", ["Ayşe"], "cuma")], [item("call the warehouse", ["Ayşe"], "cuma")])[1], "agree_owner_deadline")

    def test_still_disagrees(self):
        self.assertFalse(labels_agree(self.GEN, self.GEN[:1])[0])  # count
        swapped = [item("x", ["Ayşe"], "cuma"), item("y", ["Kaan"], None)]
        self.assertFalse(labels_agree(self.GEN, swapped)[0])  # deadline on the other person's task
        self.assertFalse(labels_agree(self.GEN, [item("x", [], "cuma"), item("y", ["Ayşe"], None)])[0])  # owner lost

    def test_pipeline_keeps_the_generator_label(self):
        rec = pipeline.process_generation(_slot(), _gen(SIMPLE, SIMPLE_LABEL), "stop", None)
        relabel = json.dumps({"action_items": [item("prepare the list", ["Kaan"], "cuma")]})
        pipeline.process_relabel(rec, relabel, "stop")
        self.assertEqual(rec["status"], "ok")
        self.assertEqual(rec["agreement"], "agree_owner_deadline")
        self.assertEqual(rec["label"], SIMPLE_LABEL)



class MaxNumSeqsTest(unittest.TestCase):
    def setUp(self):
        import os

        from synth import vllm_backend

        self.vb, self.os = vllm_backend, os
        self.saved = os.environ.pop(vllm_backend.MAX_NUM_SEQS_ENV, None)

    def tearDown(self):
        self.os.environ.pop(self.vb.MAX_NUM_SEQS_ENV, None)
        if self.saved is not None:
            self.os.environ[self.vb.MAX_NUM_SEQS_ENV] = self.saved

    def test_default_env_and_flag(self):
        self.assertEqual(self.vb.resolve_max_num_seqs(), 32)  # starts on a 40 GB A100 (vLLM's 256 did not)
        self.os.environ[self.vb.MAX_NUM_SEQS_ENV] = "48"
        self.assertEqual(self.vb.resolve_max_num_seqs(), 48)
        self.assertEqual(self.vb.resolve_max_num_seqs(16), 16)  # the CLI flag wins over the env var

    def test_bad_values(self):
        self.os.environ[self.vb.MAX_NUM_SEQS_ENV] = "lots"
        with self.assertRaises(ValueError):
            self.vb.resolve_max_num_seqs()
        with self.assertRaises(ValueError):
            self.vb.resolve_max_num_seqs(0)

    def test_cli_flag_parses(self):
        from unittest import mock

        from synth import __main__ as cli

        seen = {}
        with mock.patch.object(cli, "cmd_generate", side_effect=lambda a: seen.update(vars(a)) or 0):
            cli.main(["generate", "--no-leak-check", "--max-num-seqs", "8"])
            self.assertEqual(seen["max_num_seqs"], 8)
            cli.main(["generate", "--no-leak-check"])
            self.assertIsNone(seen["max_num_seqs"])  # then the env var or 32 applies


if __name__ == "__main__":
    unittest.main()
