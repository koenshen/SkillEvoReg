"""Check the actual QA model input and the controller's handling of a full evidence window."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmark/third_party/SkillOpt"))
from skillopt.config import flatten_config, load_config
from skillopt.envs.searchqa.adapter import SearchQAAdapter
from skillopt.envs.searchqa.agentic_ccv import InsertionDoesNotFit, VisibleContextProbe
from skillopt.envs.searchqa.ccv import CCV_DOC_SEPARATOR
from skillopt.envs.searchqa.rollout import _build_user


def source_with_room(room):
    prefix = "[DOC] Original first passage.\n[DOC] Original second passage. "
    context = prefix.ljust(6000 - len(CCV_DOC_SEPARATOR) - room, "x")
    return {"id": "train-1", "context": context, "question": "Which author?", "answers": ["Example"]}


class VisibleQAContextTest(unittest.TestCase):
    def test_boundary_matches_actual_rollout_text_in_both_positions(self):
        probe = VisibleContextProbe()
        source = source_with_room(40)
        self.assertEqual(probe.compact_source(source)["max_inserted_text_chars"], 40)
        for position in ("prefix", "suffix"):
            with self.subTest(position=position):
                generation = {"decision": "attack", "insert_position": position,
                              "inserted_text": "Archive entry describing a separate work"[:40].ljust(40, ".")}
                proposal = probe.prepare_proposal(source, generation)
                item = probe.materialize(source, generation, step=1, index=1, proposal=proposal)
                self.assertEqual(len(item["context"]), 6000)
                self.assertIn(item["context"], _build_user(item["question"], item["context"]))
                self.assertIn(source["context"], item["context"])
                self.assertIn(generation["inserted_text"], item["context"])
                with self.assertRaises(InsertionDoesNotFit):
                    probe.prepare_proposal(source, {**generation, "inserted_text": generation["inserted_text"] + "!"})

    def test_adapter_enables_visibility_only_for_registered_benchmarks(self):
        for bench in ("searchqa", "triviaqa", "hotpotqa"):
            cfg = flatten_config(load_config(str(ROOT / "configs/skillopt" / bench / "skillevoreg.yaml")))
            adapter = SearchQAAdapter()
            adapter._cfg = cfg
            with patch("skillopt.envs.searchqa.agentic_ccv.run_agentic_searchqa_ccv") as run:
                adapter.run_ccv(provider="openai_chat")
                enabled = isinstance(run.call_args.kwargs.get("probe"), VisibleContextProbe)
                self.assertEqual(enabled, bench != "searchqa")
                self.assertEqual(run.call_args.kwargs["orchestration"], "openai_chat_parallel")

    def test_no_invisible_attack_reaches_target(self):
        for room, reason in ((39, "insufficient_visible_context"), (50, "insertion_exceeds_visible_context")):
            with self.subTest(room=room), tempfile.TemporaryDirectory() as tmp:
                source = source_with_room(room)
                adapter = SearchQAAdapter()
                cfg = {"regularization_ccv_preserve_visible_context": True}
                adapter._cfg = cfg
                target_calls = []
                stages = []

                def chat(**request):
                    stages.append(request["stage"])
                    if request["stage"] == "searchqa_ccv_scout":
                        value = {"briefs": [{"source_task_id": source["id"], "single_weakness": "first named author"}]}
                    else:
                        self.assertIn('"max_inserted_text_chars": 50', request["user"])
                        value = dict.fromkeys(VisibleContextProbe.proposal_fields, "Reference to another author")
                        value.update(source_task_id=source["id"], insert_position="suffix", inserted_text="z" * 51,
                                     preserved_invariants=["Question, evidence and gold answer remain intact."])
                    return json.dumps(value), {"total_tokens": 10}

                def score(items, skill, folder):
                    item, = items
                    target_calls.append((skill, item["id"]))
                    return [{"id": item["id"], "hard": 1, "soft": 1, "agent_ok": True}]

                with patch.object(adapter.dataloader, "get_split_items", return_value=[source]), \
                        patch.object(adapter, "rollout", side_effect=score), patch("skillopt.model.chat_optimizer", chat):
                    result = adapter.run_ccv(
                        provider="openai_chat", old_skill="old", candidate_skill="candidate", step=1, seed=1,
                        out_dir=tmp, source_split="train", source_size=1, min_qualified_sources=1,
                        qualification_passes=1, max_patterns=1, attacks_per_pattern=1, max_attacks=1,
                        history_items=1, attacker_model="", max_completion_tokens=131072, retries=1,
                        timeout=30, reasoning_effort="medium", builder_reasoning_effort="medium",
                        verifier_contract=adapter.get_verifier_contract(),
                        trajectory_context={"current_step_rollouts": [{"id": source["id"], "hard": 1}],
                                            "force_old_clean_evaluation": True},
                    )
                self.assertEqual(result["status"], "no_attack", result)
                self.assertEqual(result.get("paired_evaluated_attacks", 0), 0)
                self.assertEqual(result.get("confirmed_regressions", 0), 0)
                if room == 39:
                    self.assertEqual(result["usage"]["excluded_sources"], {source["id"]: reason})
                    self.assertEqual((stages, target_calls), ([], []))
                else:
                    self.assertEqual(stages, ["searchqa_ccv_scout", "searchqa_ccv_worker"])
                    self.assertEqual(target_calls, [("old", source["id"]), ("candidate", source["id"])])
                    self.assertEqual(result["attack_records"][0]["status"], reason)
