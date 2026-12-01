"""Exercise the native loop and terminal resume with deterministic rollout/reflect."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmark/third_party/SkillOpt"))
from skillopt.config import flatten_config, load_config
from skillopt.engine.trainer import ReflACTTrainer
from skillopt.envs.searchqa.adapter import SearchQAAdapter


class AdaptiveLoopTest(unittest.TestCase):
    def test_skip_steps_stop_at_the_configured_boundary_and_resume_without_more_requests(self):
        for fraction, expected in ((0.5, 40), (0.75, 60)):
            with self.subTest(fraction=fraction), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                for split in ("train", "val", "test"):
                    directory = base / split
                    directory.mkdir()
                    items = [{"id": f"{split}-{i}", "question": "Q", "answers": ["A"], "context": "Q/A"}
                             for i in range(4)]
                    (directory / "items.json").write_text(json.dumps(items))
                cfg = flatten_config(load_config(str(ROOT / "configs/skillopt/searchqa/skillevoreg.yaml")))
                cfg.update(train_size=4, batch_size=1, split_mode="split_dir", split_dir=str(base),
                           out_root=str(base / "run"), selection_early_stop=True, selection_early_stop_batch=4,
                           train_early_stop=True, train_early_stop_rho=fraction,
                           epoch_end_eval_script="", eval_test=False, regularization_ccv_provider="openai_chat")
                cfg["skill_init"] = str(ROOT / cfg["skill_init"])
                adapter = SearchQAAdapter(split_dir=str(base), split_mode="split_dir")
                calls = []

                def score(items, skill, folder, **kwargs):
                    rows = [{"id": item["id"], "hard": 0.0, "soft": 0.0, "agent_ok": True} for item in items]
                    self.assertFalse(any(row["id"].startswith("test") for row in rows))
                    path = Path(folder)
                    path.mkdir(parents=True, exist_ok=True)
                    (path / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
                    calls.append(path.name)
                    return rows

                with patch.object(adapter, "rollout", side_effect=score), patch.object(adapter, "reflect", return_value=[]):
                    summary = ReflACTTrainer(cfg.copy(), adapter).train()
                    self.assertEqual(summary["total_steps"], expected)
                    self.assertTrue(summary["train_early_stop"]["stopped"])
                    self.assertEqual(summary["train_early_stop"]["step"], expected)
                    self.assertEqual(summary["train_early_stop"]["planned_steps"], 80)
                    self.assertEqual(calls.count("rollout"), expected)
                    n_before_resume = len(calls)
                    resumed = ReflACTTrainer(cfg.copy(), adapter).train()
                    self.assertEqual(resumed["total_steps"], expected)
                    self.assertEqual(len(calls), n_before_resume)
                    self.assertTrue(resumed["train_early_stop"]["stopped"])
                    self.assertEqual(resumed["epoch_stats"][-1]["current_score_at_epoch_end"], 0.0)
