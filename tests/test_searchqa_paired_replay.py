"""Replay a completed fixed run from artifacts alone, including tie and early-cut outcomes."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import replay_searchqa_early_stop as replay


class PairedReplayTest(unittest.TestCase):
    def test_frozen_original_tie_and_loser(self):
        manifest = ROOT / "data/manifests/benchmark__third_party__SkillOpt__data__searchqa_split__val__items.json"
        panel = json.loads(manifest.read_text())["task_ids"][:8]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = root / "train"
            train.mkdir()
            config = {"env": "searchqa", "gate_metric": "hard", "paired_selection_repeats": 2,
                      "regularization_step_local_pipeline": True, "sel_env_num": 8,
                      "num_epochs": 8, "steps_per_epoch": 10}
            (train / "config.json").write_text(json.dumps(config))

            def write_scores(path, hard):
                path.parent.mkdir(parents=True)
                rows = [{"id": q, "hard": hard, "soft": hard, "agent_ok": True,
                         "usage": {"total_tokens": 5}} for q in reversed(panel)]
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))

            write_scores(train / "selection_eval_baseline/results.jsonl", 1)
            (root / "train_dev_llm.jsonl").touch()
            records = []
            for step, cand in ((1, 0), (2, 1)):
                decision = {"accepted": bool(cand), "complexity_cost": 0,
                            "complexity_reduction": 0.4, "complexity_bonus": 0.01}
                records.append({"step": step, "action": "accept" if cand else "regularization_reject",
                                "paired_selection": {"repeats": 2}, "selection_hard": cand,
                                "incumbent_selection_hard": 1, "skillevoreg": {"decision": decision}})
                base = train / f"steps/step_{step:04d}/selection_eval_paired"
                write_scores(base.parent / "rollout/results.jsonl", 1)
                for repeat in (1, 2):
                    for role, hard in (("incumbent", 1), ("candidate", cand)):
                        write_scores(base / f"repeat_{repeat:02d}" / role / "results.jsonl", hard)
            (train / "history.json").write_text(json.dumps(records))
            result = replay.replay(root)
            lose, tie = result["steps"]
            self.assertTrue(lose["matches_original"])
            self.assertTrue(tie["matches_original"])
            self.assertEqual(lose["candidate_ids_evaluated"], 4)
            self.assertEqual(lose["candidate_saved"]["known_llm_tokens"], 40)
            self.assertEqual(tie["candidate_ids_evaluated"], 8)
            self.assertEqual(tie["candidate_saved"]["question_responses"], 0)
            self.assertEqual(result["training_stop_state"][0.5]["threshold_step"], 40)
            self.assertEqual(result["training_stop_state"][0.75]["threshold_step"], 60)
            # The archived accept/reject decision remains an independent check on the replay.
            records[0]["skillevoreg"]["decision"]["accepted"] = True
            (train / "history.json").write_text(json.dumps(records))
            with self.assertRaisesRegex(ValueError, "original accepted"):
                replay.replay(root)


if __name__ == "__main__":
    unittest.main()
