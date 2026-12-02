"""Offline BIRD entrypoint checks with deterministic stand-ins for the two model phases."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_bird_fixed
import run_searchqa_fixed as runner


class BirdFixedRunTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.data = self.root / "splits"
        self.dbs = self.root / "databases"
        (self.dbs / "demo").mkdir(parents=True)
        with sqlite3.connect(self.dbs / "demo/demo.sqlite") as connection:
            connection.execute("CREATE TABLE demo (x integer)")
        self.outputs = self.root / "outputs"
        hashes = {}
        for split, n in (("train", 834), ("val", 200), ("test", 500)):
            path = self.data / split / "items.json"
            path.parent.mkdir(parents=True)
            rows = [{"id": f"{split}-{i}", "db_id": "demo"} for i in range(n)]
            path.write_text(json.dumps(rows))
            hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()
        for name in ("bird", "searchqa"):
            cfg = Path("configs/skillopt") / name / "skillevoreg.yaml"
            (self.root / cfg).parent.mkdir(parents=True)
            shutil.copyfile(runner.ROOT / cfg, self.root / cfg)
        manifest = self.root / "data/manifests/bird_fixed.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps(hashes))
        self.patch(patch.object(runner, "ROOT", self.root))
        self.patch(patch.dict(os.environ, {
            "OPENAI_COMPATIBLE_MODEL": "offline-model", "OPENAI_COMPATIBLE_API_KEY": "unused",
            "OPENAI_COMPATIBLE_BASE_URL": "https://example.invalid/v1", "SKILLOPT_WORKERS": "24",
            "TARGET_OPENAI_COMPATIBLE_MAX_TOKENS": "131072", "OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS": "131072",
            "EMBEDDING_MODEL": "BAAI/bge-m3", "EMBEDDING_API_KEY": "unused",
            "EMBEDDING_BASE_URL": "https://example.invalid/v1/embeddings",
        }))
        self.patch(patch.object(runner.subprocess, "check_output", return_value="commit123"))
        self.phases = []
        self.stop_step = None
        self.duplicate_id = False

    def patch(self, patcher):
        obj = patcher.start()
        self.addCleanup(patcher.stop)
        return obj

    def fake_phase(self, args, env, out, phase):
        self.phases.append(phase)
        config = yaml.safe_load((out / "effective_config.yaml").read_text())
        self.assertEqual(config["env"]["name"], "bird")
        self.assertFalse(config["evaluation"]["eval_test"])
        self.assertEqual(config["evaluation"]["epoch_end_eval_script"], "")
        self.assertEqual(config["regularization"]["ccv_source_split"], "train")
        self.assertEqual(config["regularization"]["ccv_provider"], "openai_chat")
        self.assertEqual(config["regularization"]["embedding_model"], "BAAI/bge-m3")
        audit = {"api": "chat", "role": "target", "deployment": "offline-model",
                 "max_tokens": 131072, "status": "success", "total_tokens": 15,
                 "prompt_tokens": 5, "completion_tokens": 10}
        (out / f"{phase}_llm.jsonl").write_text(json.dumps(audit) + "\n")
        if phase == "train_dev":
            self.assertEqual(args[:2], [runner.DRIVER, "train"])
            train = Path(config["env"]["out_root"])
            (train / "skills").mkdir(parents=True)
            per = config["train"]["steps_per_epoch"]
            plan = config["train"]["num_epochs"] * per
            stop = self.stop_step or plan
            stats = []
            for start in range(1, stop + 1, per):
                steps = list(range(start, min(start + per - 1, stop) + 1))
                epoch = len(stats) + 1
                stats.append({"epoch": epoch, "steps": steps,
                              "current_score_at_epoch_end": 1.0 if epoch == 2 else 0.5})
                (train / "skills" / f"skill_v{steps[-1]:04d}.md").write_text(f"epoch {epoch}")
            summary = {"total_steps": stop, "epoch_stats": stats}
            if config["evaluation"].get("selection_early_stop"):
                summary["screening_summary"] = {"n_candidates": 1}
            if self.stop_step:
                summary["train_early_stop"] = {"step": stop, "stopped": True, "planned_steps": plan}
            runner.save(train / "summary.json", summary)
        elif phase == "test":
            self.assertEqual(self.phases, ["train_dev", "test"])
            self.assertEqual(args[args.index("--split") + 1], "valid_unseen")
            self.assertEqual(Path(args[args.index("--skill") + 1]).read_text(), "epoch 2")
            test_dir = Path(args[args.index("--out_root") + 1])
            test_dir.mkdir()
            rows = [{"id": f"test-{i}", "hard": int(i % 2 == 0), "agent_ok": True} for i in range(500)]
            if self.duplicate_id:
                rows[-1]["id"] = rows[0]["id"]
            (test_dir / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            runner.save(test_dir / "eval_summary.json", {"hard": 0.5, "soft": 0.5, "n_items": 500})
        else:
            self.fail(f"Unexpected phase {phase}")

    def launch(self, *flags):
        argv = ["run_bird_fixed.py", "--split-dir", str(self.data), "--db-root", str(self.dbs),
                "--output-root", str(self.outputs), *flags]
        with patch.object(sys, "argv", argv), patch.object(runner, "run_phase", side_effect=self.fake_phase):
            run_bird_fixed.main()
        return next(self.outputs.iterdir())

    def test_full_freezes_best_epoch_and_scores_all_fixed_ids_once(self):
        self.stop_step = 127  # Partial seventh epoch, one step after the rho075 threshold.
        out = self.launch("--full", "--early-stop", "rho075")
        self.assertEqual(self.phases, ["train_dev", "test"])
        report = json.loads((out / "summary.json").read_text())
        self.assertEqual((report["planned_steps"], report["steps"], report["delivery"]["step"]), (168, 127, 42))
        self.assertEqual(report["test"], {"n_items": 500, "ex": 0.5, "failed": 0})
        manifest = json.loads((out / "manifest.json").read_text())
        self.assertEqual((manifest["benchmark"], manifest["db_root"]), ("bird", str(self.dbs)))
        self.assertEqual(manifest["splits"]["val"]["count"], 200)
        phases = json.loads((out / "phase_token_usage.json").read_text())
        self.assertEqual([phases[p]["llm"]["total_tokens"] for p in ("train_dev", "test")], [15, 15])

    def test_original_and_three_modes_only_change_the_stopping_settings(self):
        for mode in (None, "mild", "rho075", "rho050"):
            cfg = runner.build_config(self.data, self.root / "train", False, mode,
                                      benchmark="bird", db_root=self.dbs)
            e, t = cfg["evaluation"], cfg["train"]
            self.assertEqual((t["num_epochs"], t["steps_per_epoch"], t["train_size"], t["batch_size"]),
                             (8, 21, 834, 40))
            self.assertEqual((e["sel_env_num"], e["paired_selection_repeats"], e["gate_metric"]), (0, 2, "hard"))
            self.assertEqual((cfg["env"]["sql_timeout"], cfg["env"]["db_root"]), (30, str(self.dbs)))
            self.assertEqual(bool(e.get("selection_early_stop")), mode is not None)
            self.assertEqual(bool(e.get("train_early_stop")), mode in ("rho050", "rho075"))
            if mode:
                self.assertEqual(e["selection_early_stop_batch"], 4)
            if mode in ("rho050", "rho075"):
                self.assertEqual(e["train_early_stop_rho"], 0.5 if mode == "rho050" else 0.75)

    def test_check_exercises_one_training_step_without_test(self):
        out = self.launch("--check", "--early-stop", "mild")
        self.assertEqual(self.phases, ["train_dev"])
        report = json.loads((out / "summary.json").read_text())
        self.assertEqual(report["steps"], 1)
        self.assertNotIn("test", report)

    def test_invalid_data_and_database_are_rejected_before_any_model_phase(self):
        val = self.data / "val/items.json"
        data = val.read_bytes()
        val.write_bytes(data + b" ")
        with self.assertRaisesRegex(ValueError, "BIRD val differs"):
            self.launch("--full")
        val.write_bytes(data)
        (self.dbs / "demo/demo.sqlite").unlink()
        with self.assertRaises(FileNotFoundError):
            self.launch("--full")
        self.assertEqual(self.phases, [])

    def test_duplicate_final_test_question_is_rejected(self):
        self.duplicate_id = True
        with self.assertRaisesRegex(RuntimeError, "500 fixed IDs"):
            self.launch("--full")


if __name__ == "__main__":
    unittest.main()
