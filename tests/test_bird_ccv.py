"""The BIRD probe changes one SQL schema note and uses the native paired decision."""
import json
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

HOST = Path(__file__).resolve().parents[1] / "benchmark/third_party/SkillOpt"
sys.path.insert(0, str(HOST))
from skillopt.engine.trainer import _build_step_local_ccv_feedback
from skillopt.envs.bird.ccv import BirdProbe, VERIFIER_CONTRACT, run_bird_ccv


PROMPT = """Database Engine:
SQLite

Database Schema:
CREATE TABLE "Race results" (
    raceId integer,
    points integer,
    PRIMARY KEY (raceId)
);
This schema describes the database's structure, including tables and columns.

Question:
Which race earned one point?
"""
SOURCE = {
    "id": "858", "db_id": "races", "question": "Which race earned one point?",
    "evidence": "race means raceId", "prompt": PROMPT,
    "SQL": "SELECT raceId FROM [Race results] WHERE points = 1 /* gold-only */",
}

PROPOSAL = {
    "source_task_id": "858", "insert_position": "suffix",
    "table": "Race results", "columns": ["raceId", "points"],
    "expected_candidate_failure": "The candidate may apply the wrong scope for points.",
    "why_old_should_still_pass": "The original rule checks the question's scope.",
    "hypothesis": "The changed rule overweights matching column names.",
    "skill_delta_evidence": "Prefers the first matching table.",
    "trajectory_evidence": "Both skills solved the ordinary source.",
    "true_invariant": "The question concerns one race.",
    "preserved_invariants": ["Same query target and database."],
    "intervention": "Highlight the two genuine columns in the schema.",
    "difficulty_control": "Only an existing schema fact is repeated.",
    "causal_trigger": "Highlighting both column names encourages the new shortcut.",
    "why_clean_source_does_not_trigger": "The two names are not highlighted together.",
}


class BirdCCVTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        dbdir = self.root / "races"
        dbdir.mkdir()
        with closing(sqlite3.connect(str(dbdir / "races.sqlite"))) as cn:
            cn.execute("CREATE TABLE [Race results] (raceId INTEGER, points INTEGER, undisplayed INTEGER)")
        self.probe = BirdProbe(self.root)

    def test_materialization_and_truthful_identifiers(self):
        self.assertEqual(self.probe.compact_source(SOURCE)["tables"], {"Race results": ["raceId", "points"]})
        self.assertNotIn("gold-only", json.dumps(self.probe.compact_source(SOURCE)))
        for position in ("prefix", "suffix"):
            payload = self.probe.prepare_proposal(SOURCE, {**PROPOSAL, "insert_position": position,
                                                           "inserted_text": "whatever the model wrote"})
            row = self.probe.materialize(SOURCE, payload, step=1, index=1, proposal=payload)
            note = payload["inserted_text"]
            sep = note + "\n" if position == "prefix" else "\n" + note
            self.assertEqual(row["prompt"].replace(sep, "", 1), PROMPT)
            self.assertLess(row["prompt"].index("Database Schema:"), row["prompt"].index(note))
            self.assertLess(row["prompt"].index(note), row["prompt"].index("This schema describes"))
            self.assertEqual(row["SQL"], SOURCE["SQL"])
            self.assertNotIn("whatever the model wrote", row["prompt"])
        for invalid in ({"table": "fake"}, {"columns": ["missing"]}, {"columns": ["undisplayed"]},
                        {"columns": ["points", "points"]}, {"columns": []}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.probe.prepare_proposal(SOURCE, {**PROPOSAL, **invalid})

    def test_paired_outcomes_with_direct_chat(self):
        class Adapter:
            _cfg = {}

            def __init__(self, root, case):
                self.db_root, self.case, self.calls = root, case, []
                self.dataloader = self

            def get_split_items(self, split):
                assert split == "train"
                return [SOURCE]

            def rollout(self, items, skill, out_dir):
                item, = items
                mutated = "ccv_intervention" in item
                self.calls.append((skill, mutated))
                hard = int(not (mutated and ((skill == "candidate" and self.case != "both_pass")
                                             or (skill == "old" and self.case == "old_failed")))
                           and not (skill == "candidate" and self.case == "bad_clean"))
                return [{"id": item["id"], "hard": hard, "soft": hard, "db_id": item["db_id"],
                         "agent_ok": True, "verifier_error": self.case == "infra" and mutated and skill == "candidate",
                         "exec_status": "ok", "predicted_sql": "SELECT 1" if hard else "SELECT 2"}]

        for case, expected, regressions, pairs in [
            ("regression", "complete", 1, 1), ("both_pass", "complete", 0, 1),
            ("bad_clean", "inconclusive", 0, 0), ("old_failed", "no_attack", 0, 0),
            ("infra", "error", 0, 0), ("no_brief", "no_attack", 0, 0),
        ]:
            with self.subTest(case=case):
                adapter = Adapter(self.root, case)
                stages = []

                def chat(**request):
                    self.assertEqual(request["max_completion_tokens"], 131072)
                    self.assertNotIn("gold-only", request["user"])
                    stages.append(request["stage"])
                    if request["stage"] == "bird_ccv_scout":
                        briefs = [] if case == "no_brief" else [{"source_task_id": "858", "single_weakness": "scope"}]
                        return json.dumps({"briefs": briefs}), {"total_tokens": 20}
                    self.assertEqual(request["stage"], "bird_ccv_worker")
                    return json.dumps(PROPOSAL), {"total_tokens": 20}

                with patch("skillopt.model.chat_optimizer", chat):
                    result = run_bird_ccv(
                        adapter, provider="openai_chat", old_skill="old", candidate_skill="candidate",
                        step=1, seed=1, out_dir=str(self.root / case), source_size=1,
                        max_patterns=1, attacks_per_pattern=1, max_attacks=1, history_items=1,
                        attacker_model="", max_completion_tokens=131072, timeout=30, retries=1,
                        reasoning_effort="medium", builder_reasoning_effort="medium",
                        verifier_contract=VERIFIER_CONTRACT,
                        trajectory_context={"current_step_rollouts": [{"id": "858", "hard": 1}],
                                            "force_old_clean_evaluation": True},
                    )
                self.assertEqual(result["status"], expected, result)
                self.assertEqual(result.get("confirmed_regressions", 0), regressions)
                self.assertEqual(result.get("paired_evaluated_attacks", 0), pairs)
                if case == "no_brief":
                    self.assertEqual(adapter.calls, [])
                elif case == "bad_clean":
                    self.assertEqual(adapter.calls, [("old", False), ("candidate", False)])
                elif case == "old_failed":
                    self.assertEqual(adapter.calls[-1], ("old", True))
                    self.assertNotIn(("candidate", True), adapter.calls)
                else:
                    self.assertEqual(adapter.calls, [("old", False), ("candidate", False),
                                                     ("old", True), ("candidate", True)])
                    self.assertEqual(stages, ["bird_ccv_scout", "bird_ccv_worker"])
                if regressions:
                    rec = result["attack_records"][0]
                    self.assertEqual(rec["old_result"]["predicted_sql"], "SELECT 1")
                    self.assertEqual(rec["candidate_result"]["predicted_sql"], "SELECT 2")
                    feedback = _build_step_local_ccv_feedback(result)
                    observed = feedback["ccv"]["counterexamples"][0]["observed_pair"]
                    self.assertEqual(observed["old_result"]["predicted_sql"], "SELECT 1")
                    self.assertEqual(observed["candidate_result"]["predicted_sql"], "SELECT 2")


if __name__ == "__main__":
    unittest.main()
