"""Check BIRD EX, the target prompt, and both native environment registries."""
import json
from pathlib import Path
import runpy
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

HOST = Path(__file__).resolve().parents[1] / "benchmark/third_party/SkillOpt"
sys.path.insert(0, str(HOST))

from skillopt.envs.bird import rollout
from skillopt.envs.bird.adapter import BirdAdapter
from skillopt.envs.bird.evaluator import evaluate, execution_match


class BirdEnvironmentTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db_root = self.root / "databases"
        self.database = self.db_root / "demo/demo.sqlite"
        self.database.parent.mkdir(parents=True)
        with sqlite3.connect(self.database) as db:
            db.execute("CREATE TABLE scores (name TEXT, points INTEGER)")
            db.executemany("INSERT INTO scores VALUES (?, ?)", [
                ("Ada", 4), ("Ada", 4), ("Bo", 3),
            ])
        self.gold = "SELECT name FROM scores WHERE points = 4"
        self.item = {"id": "42", "question_id": 42, "db_id": "demo",
                     "prompt": "Given scores(name, points), who got four points?",
                     "question": "Who got four points?", "evidence": "points are integers",
                     "difficulty": "simple", "SQL": self.gold}

    def test_ex_uses_query_result_sets(self):
        for answer, expected in [
            ("```sql\nSELECT DISTINCT name FROM scores WHERE points = 4;\n```", 1),
            ("SELECT name FROM scores WHERE points = 3", 0),
            ("SELECT name, points FROM scores WHERE points = 4", 0),
            ("SELECT broken_column FROM scores", 0),
            ("", 0),
            ("UPDATE scores SET points = 4", 0),
        ]:
            with self.subTest(answer=answer):
                result = evaluate(answer, self.gold, str(self.database))
                self.assertEqual(result["res"], expected)
                self.assertFalse(result["verifier_error"])
        result = execution_match("SELECT 1 WHERE 0", "SELECT name FROM scores WHERE 0",
                                 str(self.database))
        self.assertEqual(result["res"], 1)
        meta = execution_match(
            "SELECT name FROM pragma_table_info('scores')",
            "SELECT 'name' UNION ALL SELECT 'points'", str(self.database),
        )
        self.assertEqual(meta["res"], 1)
        # The rejected write above must leave the scoring fixture unchanged.
        with sqlite3.connect(self.database) as db:
            self.assertEqual(db.execute("SELECT SUM(points) FROM scores").fetchone(), (11,))

    def test_unavailable_verifier_is_distinct_from_an_incorrect_query(self):
        path = str(self.database)
        missing = execution_match("SELECT 1", self.gold, path + ".missing")
        broken_gold = execution_match("SELECT 1", "SELECT absent FROM scores", path)
        for result in [missing, broken_gold]:
            self.assertTrue(result["verifier_error"])
            self.assertEqual(result["res"], 0)
        long_sql = ("WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL "
                    "SELECT x+1 FROM n WHERE x<1000000) SELECT sum(x) FROM n")
        for pred, gold, infra in [(long_sql, "SELECT 1", False), ("SELECT 1", long_sql, True)]:
            with self.subTest(infrastructure=infra):
                result = execution_match(pred, gold, path, timeout=0)
                self.assertEqual(result["status"], "timeout")
                self.assertEqual(result["res"], 0)
                self.assertEqual(result["verifier_error"], infra)

    def test_prompt_and_item_usage(self):
        usage = {"prompt_tokens": 31, "completion_tokens": 12, "total_tokens": 43}
        with patch.object(rollout, "chat_target", return_value=(self.gold, usage)) as chat:
            row = rollout.process_one(self.item, str(self.root / "rollout"),
                                      "Use the schema.", str(self.db_root),
                                      max_completion_tokens=131072)
        request = chat.call_args.kwargs
        self.assertEqual(request["system"], "Use the schema.")
        self.assertEqual(request["user"], self.item["prompt"])
        self.assertNotIn(self.gold, request["user"])
        self.assertEqual(request["max_completion_tokens"], 131072)
        self.assertEqual(row["usage"], {**usage, "calls": 1})
        self.assertEqual((row["hard"], row["soft"], row["verifier_error"]), (1, 1.0, False))
        conversation = self.root / "rollout/predictions/42/conversation.json"
        self.assertIn("Gold SQL:", json.loads(conversation.read_text())[-1]["content"])

    def test_paired_screen_uses_execution_scores_and_keeps_a_viable_tie(self):
        from skillopt.engine.trainer import _format_step_buffer
        from skillopt.evaluation.paired_screen import PairedDevHistory, screen_paired_candidate

        questions = [{**self.item, "id": str(i)} for i in range(8)]
        adapter = BirdAdapter(db_root=str(self.db_root), workers=2)
        costs = Mock()
        costs.paired_screen_costs.return_value = (0.0, 0.01)
        for candidate, sql, viable in [
            ("wrong-query", "SELECT name FROM scores WHERE points = 3", False),
            ("different-equivalent-query", "SELECT DISTINCT name FROM scores WHERE points = 4", True),
        ]:
            def answer(*, system, **kwargs):
                return (self.gold if system == "incumbent" else sql), {}

            with self.subTest(candidate=candidate), patch.object(rollout, "chat_target", side_effect=answer):
                pair = screen_paired_candidate(
                    adapter=adapter, panels=[(11, questions), (12, questions)],
                    incumbent="incumbent", candidate=candidate, directory=self.root / candidate,
                    history=PairedDevHistory(), regularizer=costs, step=1, batch_size=4,
                )
                screen = pair["paired_screen"]
                self.assertEqual(screen["complete"], viable)
                self.assertEqual(screen["evaluated_requests"], 16 if viable else 8)
                if viable:
                    self.assertEqual(pair["candidate_hard"], 1.0)
                    self.assertEqual(pair["incumbent_hard"], 1.0)
                else:
                    self.assertIsNone(pair["candidate_hard"])
                    self.assertEqual(screen["upper"], 0.5)
                    text = _format_step_buffer([{
                        "step": 1, "action": "reject", "rejected_edits": [{"op": "append"}],
                        "score_after_interval": screen,
                    }], hard_metric="EX")
                    self.assertIn("EX in [0.0000, 0.5000]", text)

    def test_verifier_outage_is_excluded_from_hardness_and_progress(self):
        from skillopt.evaluation.paired_screen import PairedDevHistory, paired_progress

        row = {"id": "42", "hard": 0, "agent_ok": True, "verifier_error": True}
        history = PairedDevHistory()
        history.observe([row])
        self.assertEqual(history.counts, {})
        sheets = [{"42": row}, {"42": row}]
        self.assertFalse(paired_progress(sheets, sheets)["signal_valid"])

    def test_train_and_final_eval_registries_use_correct_splits(self):
        data = self.root / "split"
        for part in ["train", "val", "test"]:
            (data / part).mkdir(parents=True)
            (data / part / "items.json").write_text(json.dumps([{**self.item, "id": part}]))
        cfg = {"env": "bird", "db_root": str(self.db_root), "split_dir": str(data),
               "sql_timeout": 27}
        for name in ["train", "eval_only"]:
            with self.subTest(entry=name):
                get_adapter = runpy.run_path(str(HOST / "scripts" / (name + ".py")))["get_adapter"]
                adapter = get_adapter(cfg)
                self.assertIsInstance(adapter, BirdAdapter)
                self.assertEqual(adapter.sql_timeout, 27)
                adapter.setup(cfg)
                self.assertEqual(adapter.dataloader.get_split_items("valid_seen")[0]["id"], "val")
                self.assertEqual(adapter.dataloader.get_split_items("valid_unseen")[0]["id"], "test")


if __name__ == "__main__":
    unittest.main()
