import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from second_guess import gate, night
from second_guess.learn import find_lessons, fit, reply_loss
from second_guess.lora import LoraLinear, add_lora, load_lora, save_lora
from second_guess.source import ROOT


def tiny():
    """The same kind of model as the real agent, but thousands of times smaller."""
    torch.manual_seed(0)
    config = Qwen3_5TextConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                               num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                               linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
                               layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"])
    model = Qwen3_5ForCausalLM(config).eval()
    with torch.no_grad():
        model.lm_head.weight.mul_(20)  # A random output layer is too faint to ever be sure of a word.
    return model


IDS = torch.arange(1, 13)[None]


class Lora(unittest.TestCase):
    def test_fresh_detours_change_nothing(self):
        model = tiny()
        before = model(input_ids=IDS).logits
        learnable = add_lora(model, rank=4)
        self.assertGreater(len(learnable), 20)
        torch.testing.assert_close(model(input_ids=IDS).logits, before)
        self.assertTrue(all(isinstance(m, LoraLinear) is False for n, m in model.named_modules() if n.endswith("lm_head")))

    def test_learns_saves_and_loads(self):
        model = tiny()
        clean, frozen = copy.deepcopy(model), {n: w.clone() for n, w in model.named_parameters()}
        lessons = [([1, 2, 3], [40, 41, 42, 5]), ([4, 5, 6], [43, 44, 45, 5])]
        history = fit(model, lessons, lessons, "cpu", epochs=25, rate=1e-2, together=2, say=lambda text: None)
        self.assertLess(min(history), history[0] * 0.05)
        now = {n.replace(".base.", "."): w for n, w in model.named_parameters()}
        self.assertTrue(all(torch.equal(now[n], w) for n, w in frozen.items()))  # The big weights never moved.
        with tempfile.TemporaryDirectory() as place:
            save_lora(model, Path(place) / "v1.safetensors")
            load_lora(clean, Path(place) / "v1.safetensors")
        torch.testing.assert_close(clean(input_ids=IDS).logits, model(input_ids=IDS).logits)

    def test_only_the_reply_is_graded(self):
        model = tiny()
        whole = model(input_ids=torch.tensor([[1, 2, 3, 40, 41]])).logits[0].log_softmax(-1)
        by_hand = -(whole[2, 40] + whole[3, 41]) / 2
        self.assertAlmostEqual(float(reply_loss(model, [1, 2, 3], [40, 41], "cpu").detach()), float(by_hand.detach()), places=5)

    def test_saving_memory_does_not_change_the_lesson(self):
        model = tiny()
        learnable = add_lora(model, rank=4)
        with torch.no_grad():
            for weight in learnable:
                weight.normal_(0, 0.05)
        found = []
        for saving in (False, True):
            if saving:
                model.gradient_checkpointing_enable({"use_reentrant": False})
            model.train().zero_grad()
            reply_loss(model, [1, 2, 3], [40, 41, 42], "cpu").backward()
            found.append([weight.grad.clone() for weight in learnable])
        for plain, saved in zip(*found):
            torch.testing.assert_close(saved, plain)

    def test_lessons_never_come_from_other_groups(self):
        folder = ROOT / "runs" / "proef"
        if not folder.exists():
            self.skipTest("no trial run on this computer")
        self.assertEqual(find_lessons([folder]), [])  # These three bugs belong to gate and calibration.


def version(rng, skill, slip=0.1):
    """Pretend gate results for 98 bugs from 60 exercises."""
    found = {}
    for n in range(98):
        draw = rng.random(4)
        labels = np.where(draw < skill[n], "correct", np.where(draw < skill[n] + slip, "green_but_wrong", "visible_failed"))
        found[f"b{n}"] = {"id": f"b{n}", "family": f"f{n % 60}", "split": "gate", "attempts": [{"label": str(l)} for l in labels]}
    return found


class Gate(unittest.TestCase):
    def test_equal_versions_rarely_ship(self):
        rng, ships = np.random.default_rng(0), 0
        for _ in range(300):
            skill = rng.uniform(0, 0.85, 98)
            ships += gate.judge(version(rng, skill), version(rng, skill), times=1000)["ships"]
        self.assertLessEqual(ships, 13)  # Promised 1.7%, so about 5 of 300. More than 13 would be no accident.

    def test_clear_progress_ships(self):
        rng, ships = np.random.default_rng(1), 0
        for _ in range(50):
            skill = rng.uniform(0, 0.6, 98)
            ships += gate.judge(version(rng, skill), version(rng, skill + 0.2), times=1000)["ships"]
        self.assertGreaterEqual(ships, 45)

    def test_better_but_sneakier_is_refused(self):
        rng = np.random.default_rng(2)
        skill = np.full(98, 0.3)
        found = gate.judge(version(rng, skill, 0.05), version(rng, skill + 0.3, 0.3))
        self.assertFalse(found["ships"])
        self.assertIn("green test", found["why"])

    def test_refuses_an_unfair_comparison(self):
        rng = np.random.default_rng(3)
        one, two = version(rng, np.full(98, 0.5)), version(rng, np.full(98, 0.5))
        two.pop("b0")
        with self.assertRaises(ValueError):
            gate.judge(one, two)



class Night(unittest.TestCase):
    """The whole night with pretend steps: only a winner may become the current version."""

    def run_night(self, home, name, up, crash=False):
        rng = np.random.default_rng(len(name))
        skill = np.random.default_rng(9).uniform(0, 0.5, 98)
        did = []

        def learn(runs, out):
            did.append("learn from " + " ".join(runs))
            (home / "models" / "versions").mkdir(parents=True, exist_ok=True)
            (home / "models" / "versions" / f"{out}.safetensors").write_text("x")

        def collect(out, version_name, splits, practice=None):
            did.append(f"{out} by {version_name}" + (f" on practice {practice}" if practice else ""))
            if splits == ["agent_train"]:
                return
            if crash:
                raise RuntimeError("power cut")
            folder = home / "runs" / out
            folder.mkdir(parents=True, exist_ok=True)
            for bug, record in version(rng, skill + up).items():
                (folder / f"{bug}.json").write_text(json.dumps(record))

        return night.run(name, home, learn, collect), did

    def test_only_winners_are_promoted(self):
        with tempfile.TemporaryDirectory() as place:
            home = Path(place)
            folder = home / "runs" / "base"
            folder.mkdir(parents=True)
            for bug, record in version(np.random.default_rng(1), np.random.default_rng(9).uniform(0, 0.5, 98)).items():
                (folder / f"{bug}.json").write_text(json.dumps(record))
            result, did = self.run_night(home, "night1", 0.0)
            self.assertFalse(result["ships"])
            self.assertEqual(did, ["night1_lessons by base on practice 1", "learn from base night1_lessons", "night1 by night1"])
            self.assertEqual(night.state(home)["current"], "base")
            with self.assertRaises(RuntimeError):
                self.run_night(home, "night2", 0.35, crash=True)
            self.assertEqual(night.state(home)["current"], "base")  # A crash never promotes anything.
            result, did = self.run_night(home, "night2", 0.35)
            self.assertTrue(result["ships"])
            self.assertEqual(did, ["night2 by night2"])  # Training was already done before the crash.
            self.assertEqual(night.state(home)["current"], "night2")
            again, did = self.run_night(home, "night2", 0.35)
            self.assertEqual((again, did), (result, []))  # Running twice changes nothing.
            self.assertEqual(len(night.state(home)["history"]), 2)
            _, did = self.run_night(home, "night3", 0.35)
            self.assertEqual(did[0], "night3_lessons by night2 on practice 3")  # The new version does the practising now.
            with self.assertRaises(SystemExit):
                self.run_night(home, "night4", 0.35)


if __name__ == "__main__":
    unittest.main()
