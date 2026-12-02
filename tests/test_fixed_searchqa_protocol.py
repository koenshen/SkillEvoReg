"""Exercise the fixed runner's real orchestration, replacing its child processes."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_searchqa_fixed as run


class SearchQAProtocolTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "splits"
        config_name = Path("configs/skillopt/searchqa/skillevoreg.yaml")
        (self.root / config_name).parent.mkdir(parents=True)
        shutil.copyfile(run.ROOT / config_name, self.root / config_name)
        manifest_dir = self.root / "data/manifests"
        manifest_dir.mkdir(parents=True)
        for split, size in (("train", 400), ("val", 200), ("test", 1400)):
            ids = [f"{split}-{index}" for index in range(size)]
            data = json.dumps([{"id": value} for value in ids]).encode()
            path = self.data / split / "items.json"
            path.parent.mkdir(parents=True)
            path.write_bytes(data)
            run.save(manifest_dir / f"benchmark__third_party__SkillOpt__data__searchqa_split__{split}__items.json",
                     {"source_sha256": hashlib.sha256(data).hexdigest(), "task_ids": ids})
        self.enter_patch(patch.object(run, "ROOT", self.root))
        self.enter_patch(patch.dict(os.environ, {
            "OPENAI_COMPATIBLE_MODEL": "offline-model", "OPENAI_COMPATIBLE_API_KEY": "unused",
            "OPENAI_COMPATIBLE_BASE_URL": "https://example.invalid/v1", "SKILLOPT_WORKERS": "24",
            "TARGET_OPENAI_COMPATIBLE_MAX_TOKENS": "131072", "OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS": "131072",
            "EMBEDDING_MODEL": "BAAI/bge-m3", "EMBEDDING_API_KEY": "unused",
            "EMBEDDING_BASE_URL": "https://example.invalid/v1/embeddings",
        }))
        self.phases = []
        self.stop_at = None

    def enter_patch(self, patcher):
        result = patcher.start()
        self.addCleanup(patcher.stop)
        return result

    def fake_phase(self, args, env, out, phase):
        self.phases.append(phase)
        cfg = yaml.safe_load((out / "effective_config.yaml").read_text())
        self.assertFalse(cfg["evaluation"]["eval_test"])
        self.assertFalse(cfg["evaluation"]["epoch_end_eval_script"])
        if phase == "ccv_check":
            self.assertEqual(self.phases, ["ccv_check"])
            self.assertNotIn("valid_unseen", args)
        elif phase == "train_dev":
            self.assertEqual(args[:2], [run.DRIVER, "train"])
            self.assertFalse((out / "test").exists())
            total = cfg["train"]["num_epochs"]
            per = cfg["train"]["steps_per_epoch"]
            train = Path(cfg["env"]["out_root"])
            (train / "skills").mkdir(parents=True)
            stats = []
            for epoch in range(1, total+1):
                steps = list(range((epoch-1)*per + 1, epoch*per + 1))
                if self.stop_at is not None:
                    steps = [step for step in steps if step <= self.stop_at]
                    if not steps:
                        break
                stats.append({"epoch": epoch, "steps": steps,
                              "current_score_at_epoch_end": 0.9 if epoch in {2, 5} else 0.5})
                (train / "skills" / f"skill_v{steps[-1]:04d}.md").write_text(f"epoch {epoch}")
            summary = {"epoch_stats": stats, "total_steps": stats[-1]["steps"][-1]}
            if cfg["evaluation"].get("selection_early_stop"):
                summary["screening_summary"] = {"n_candidates": 0}
            if self.stop_at is not None:
                summary["train_early_stop"] = {"stopped": True, "step": self.stop_at,
                                               "planned_steps": per * total}
            run.save(train / "summary.json", summary)
        elif phase == "test":
            self.assertEqual(self.phases, ["train_dev", "test"])
            self.assertEqual(args[args.index("--split")+1], "valid_unseen")
            skill = Path(args[args.index("--skill")+1])
            self.assertEqual(skill.read_text(), "epoch 2")
            test = Path(args[args.index("--out_root")+1])
            test.mkdir()
            rows = json.loads((self.data / "test/items.json").read_bytes())
            (test / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            run.save(test / "eval_summary.json", {"hard": 0.8, "soft": 0.9, "n_items": len(rows)})
        else:
            self.fail(f"Unexpected phase {phase}")

    def launch(self, *options):
        args = ["runner", *options, "--split-dir", str(self.data), "--output-root", str(self.root / "outputs")]
        audit = {"llm": {"truncated": 0, "missing_usage": 0, "errors": 0},
                 "embedding": {"calls": 1, "missing_usage": 0, "errors": 0},
                 "successful_calls_by_role": {"optimizer": 1, "target": 1}}
        existing = set((self.root / "outputs").glob("*"))
        with patch.object(sys, "argv", args), patch.object(run.subprocess, "check_output", return_value="abc123"), \
                patch.object(run, "run_phase", side_effect=self.fake_phase), \
                patch.object(run, "read_audit", return_value=audit):
            run.main()
        out, = set((self.root / "outputs").iterdir()) - existing
        return out

    def prepare_new_qa(self, benchmark):
        source = Path(__file__).resolve().parents[1]
        config = Path(f"configs/skillopt/{benchmark}/skillevoreg.yaml")
        (self.root / config).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / config, self.root / config)
        hashes = {}
        for split, size in (("train", 1600), ("val", 200), ("test", 1000)):
            rows = [{"id": f"{benchmark}-{split}-{i}"} for i in range(size)]
            data = json.dumps(rows).encode()
            (self.data / split / "items.json").write_bytes(data)
            hashes[split] = hashlib.sha256(data).hexdigest()
        run.save(self.root / f"data/manifests/{benchmark}_fixed.json", hashes)

    def test_new_qa_benchmarks_preserve_native_modes_and_delivery(self):
        for benchmark in ("triviaqa", "hotpotqa"):
            self.prepare_new_qa(benchmark)
            for mode, stop in ((None, None), ("mild", None), ("rho075", 240), ("rho050", 160)):
                with self.subTest(benchmark=benchmark, mode=mode):
                    self.phases.clear()
                    self.stop_at = stop
                    flags = ["--benchmark", benchmark, "--full"]
                    if mode:
                        flags.extend(["--early-stop", mode])
                    out = self.launch(*flags)
                    manifest = json.loads((out / "manifest.json").read_text())
                    cfg = yaml.safe_load((out / "effective_config.yaml").read_text())
                    result = json.loads((out / "summary.json").read_text())
                    self.assertEqual(manifest["benchmark"], benchmark)
                    self.assertEqual((cfg["env"]["name"], cfg["train"]["train_size"]), ("searchqa", 1600))
                    self.assertIn(f"/{benchmark}/skills/", cfg["env"]["skill_init"])
                    self.assertTrue(cfg["regularization"]["ccv_preserve_visible_context"])
                    self.assertEqual(cfg["evaluation"]["paired_selection_repeats"], 2)
                    self.assertEqual(bool(cfg["evaluation"].get("selection_early_stop")), bool(mode))
                    self.assertEqual(bool(cfg["evaluation"].get("train_early_stop")), stop is not None)
                    self.assertEqual(result["steps"], stop or 320)
                    self.assertEqual(result["delivery"]["step"], 80)
                    self.assertEqual(result["test"], {"n_items": 1000, "em": 0.8, "f1": 0.9, "failed": 0})
                    self.assertEqual(self.phases, ["train_dev", "test"])

    def test_new_qa_check_and_mismatched_benchmark(self):
        self.prepare_new_qa("hotpotqa")
        self.prepare_new_qa("triviaqa")
        # Counts match on both benchmarks. Only the published file digest distinguishes them.
        with self.assertRaisesRegex(ValueError, "HotpotQA train differs"):
            self.launch("--check", "--benchmark", "hotpotqa")
        self.assertEqual(self.phases, [])
        out = self.launch("--check", "--benchmark", "triviaqa")
        self.assertEqual(self.phases, ["train_dev"])
        result = json.loads((out / "summary.json").read_text())
        self.assertEqual(result["steps"], 1)
        self.assertNotIn("test", result)

    def test_full_runs_test_once_on_earliest_best_epoch(self):
        out = self.launch("--full")
        self.assertEqual(self.phases, ["train_dev", "test"])
        result = json.loads((out / "summary.json").read_text())
        self.assertEqual(result["steps"], 80)
        self.assertEqual(result["delivery"]["step"], 20)
        self.assertEqual(result["test"]["n_items"], 1400)

    def test_check_never_evaluates_test(self):
        out = self.launch("--check")
        self.assertEqual(self.phases, ["ccv_check", "train_dev"])
        self.assertNotIn("test", json.loads((out / "summary.json").read_text()))
        self.assertFalse((out / "test").exists())

    def test_adaptive_stop_in_epoch_five_with_one_frozen_test(self):
        self.stop_at = 43
        out = self.launch("--full", "--early-stop", "rho050")
        report = json.loads((out / "summary.json").read_text())
        self.assertEqual((report["planned_steps"], report["steps"], report["delivery"]["step"]), (80, 43, 20))
        self.assertEqual(self.phases, ["train_dev", "test"])
        stats = [{"epoch": epoch, "steps": list(range(epoch * 10 - 9, min(epoch * 10, 43) + 1)),
                  "current_score_at_epoch_end": epoch / 10} for epoch in range(1, 6)]
        self.assertEqual(run.select_delivery(stats, 8, 10, out / "train", stop_step=43)["step"], 43)
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            run.select_delivery(stats, 8, 10, out / "train")
        stats[-1]["steps"] = [41, 43]
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            run.select_delivery(stats, 8, 10, out / "train", stop_step=43)

    def test_all_screen_modes_preserve_original_schedule_and_api_config(self):
        for mode, rho in (("mild", None), ("rho050", 0.5), ("rho075", 0.75)):
            cfg = run.build_config(self.data, self.root / "train", False, mode)
            e = cfg["evaluation"]
            self.assertTrue(e["selection_early_stop"])
            self.assertEqual(e["selection_early_stop_batch"], 4)
            self.assertEqual(e["train_early_stop"], rho is not None)
            if rho is not None:
                self.assertEqual(e["train_early_stop_rho"], rho)
            self.assertEqual((e["train_early_stop_delta"], e["train_early_stop_k"],
                              e["train_early_stop_min_steps"], e["train_early_stop_lambda"]),
                             (0.5, 3, 10, 0.6))
            self.assertEqual((cfg["train"]["num_epochs"], cfg["train"]["steps_per_epoch"],
                              cfg["env"]["workers"], e["paired_selection_repeats"]), (8, 10, 24, 2))
            self.assertEqual((cfg["regularization"]["ccv_provider"], cfg["regularization"]["embedding_model"]),
                             ("openai_chat", "BAAI/bge-m3"))

    def test_mild_rejects_unexpected_training_stop(self):
        self.stop_at = 43
        with self.assertRaisesRegex(RuntimeError, "Unexpected stop"):
            self.launch("--full", "--early-stop", "mild")
        self.assertEqual(self.phases, ["train_dev"])

    def test_rho075_rejects_stop_at_59(self):
        self.stop_at = 59
        with self.assertRaisesRegex(RuntimeError, "Unexpected stop"):
            self.launch("--full", "--early-stop", "rho075")
        self.assertEqual(self.phases, ["train_dev"])

    def test_changed_bytes_with_identical_ids_block_all_model_calls(self):
        with (self.data / "val/items.json").open("ab") as stream:
            stream.write(b"\n")
        with self.assertRaisesRegex(ValueError, "val differs"):
            self.launch("--full")
        self.assertEqual(self.phases, [])


if __name__ == "__main__":
    unittest.main()
