"""Native fit/feedback integration with deterministic SearchQA responses."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmark/third_party/SkillOpt"))
from skillopt.config import flatten_config, load_config
from skillopt.engine import trainer
from skillopt.envs.searchqa.adapter import SearchQAAdapter
from skillopt.evaluation.paired_progress import observe_progress


class PairedTrainingTest(unittest.TestCase):
    def test_censored_rejection_reaches_next_reflection_as_an_interval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("train", "val", "test"):
                folder = root / split
                folder.mkdir()
                items = [{"id": f"{split}{n}", "question": "Q", "answers": ["answer"], "context": "text"}
                         for n in range(8)]
                (folder / "items.json").write_text(json.dumps(items))
            cfg = flatten_config(load_config(str(ROOT / "configs/skillopt/searchqa/skillevoreg.yaml")))
            cfg.update(skill_init=str(ROOT / cfg["skill_init"]), split_dir=str(root), out_root=str(root / "run"),
                       num_epochs=1, steps_per_epoch=2, batch_size=4, train_size=8,
                       selection_early_stop=True, selection_early_stop_batch=4,
                       train_early_stop=True, train_early_stop_rho=0.5,
                       regularization_ccv_enabled=False, regularization_complexity_enabled=False,
                       regularization_dropout_enabled=False, epoch_end_eval_script="", eval_test=False)
            adapter = SearchQAAdapter(split_dir=str(root), split_mode="split_dir")
            prompts = []
            edit = {"edits": [{"op": "append", "content": "Avoid overly broad answers when exact terms are required."}]}

            def reflect(*args, step_buffer_context="", **kwargs):
                prompts.append(step_buffer_context)
                return [edit] if len(prompts) == 1 else []

            def score(items, skill, folder, **kwargs):
                path = Path(folder)
                path.mkdir(parents=True, exist_ok=True)
                rows = []
                for item in items:
                    qid = item["id"]
                    self.assertFalse(qid.startswith("test"))
                    if path.name == "selection_eval_baseline":
                        hit = int(qid == "val0")
                    elif path.name == "incumbent":
                        hit = int(qid != "val7")
                    else:
                        hit = 0
                    rows.append({"id": qid, "hard": hit, "soft": float(hit), "agent_ok": True})
                (path / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
                return rows

            with patch.object(adapter, "rollout", side_effect=score), patch.object(adapter, "reflect", side_effect=reflect), \
                    patch.object(trainer, "merge_patches", return_value=edit), \
                    patch.object(trainer, "rank_and_select", return_value=edit):
                summary = trainer.ReflACTTrainer(cfg, adapter).train()

            first = json.loads((root / "run/history.json").read_text())[0]
            self.assertEqual(first["action"], "regularization_reject")
            self.assertIsNone(first["selection_hard"])
            self.assertIsNone(first["selection_soft"])
            self.assertIsNone(first["candidate_gate_score"])
            self.assertEqual(first["current_score"], 7 / 8)
            self.assertEqual(first["paired_screen"]["evaluated_requests"], 8)
            self.assertEqual(first["paired_screen"]["upper"], 0.5)
            self.assertIn("EM in [0.0000, 0.5000] after 8/16 answers", prompts[1])
            self.assertEqual(summary["screening_summary"]["omitted_candidate_requests"], 8)
            self.assertEqual(summary["epoch_stats"][0]["current_score_at_epoch_end"], 7 / 8)
            self.assertEqual((root / "run/skills/skill_v0000.md").read_bytes(),
                             (root / "run/skills/skill_v0001.md").read_bytes())

    def test_invalid_observation_breaks_patience_and_does_not_decay_cusum(self):
        state = None
        for step in range(1, 11):
            state = observe_progress(state, step=step, planned_steps=20, rho=0.5, z=0, valid=step != 10)
        self.assertFalse(state["stopped"])
        self.assertEqual(state["flat_steps"], 0)
        self.assertIsNone(state["z"])
        for step in range(11, 14):
            state = observe_progress(state, step=step, planned_steps=20, rho=0.5, z=0)
        self.assertTrue(state["stopped"])
        self.assertEqual(state["step"], 13)
