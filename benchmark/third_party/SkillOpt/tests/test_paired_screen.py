import json
from pathlib import Path
from unittest import TestCase
from tempfile import TemporaryDirectory

from skillopt.evaluation.paired_screen import (
    PairedDevHistory, paired_bounds, rejection_reason, screen_paired_candidate,
)


class FixedRows:
    def __init__(self, incumbent, candidate, failure=None):
        self.incumbent = incumbent
        self.candidate = candidate
        self.failure = failure
        self.paid = []

    def rollout(self, items, skill, path):
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        results = directory / "results.jsonl"
        if results.exists():
            return [json.loads(line) for line in results.read_text().splitlines()]
        repeat = 0 if "repeat_01" in directory.parts else 1
        self.paid.append((skill, repeat, [x["id"] for x in items]))
        sheet = self.incumbent if skill == "old" else self.candidate
        rows = []
        for item in reversed(items):   # a provider can finish requests in any order
            qid = item["id"]
            score = sheet[repeat][int(qid)]
            rows.append({"id": qid, "hard": score, "soft": float(score),
                         "agent_ok": (skill, repeat, qid) != self.failure})
        results.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return rows


class FixedCosts:
    def __init__(self, penalty=0, bonus=0):
        self.terms = (penalty, bonus)

    def paired_screen_costs(self, old, new, step):
        return self.terms


class PairedScreenTests(TestCase):
    def screen(self, fake, root, history=None, costs=None, candidate="new"):
        items = [{"id": str(i)} for i in range(len(fake.incumbent[0]))]
        return screen_paired_candidate(
            adapter=fake, panels=[(102, items), (103, items)], incumbent="old",
            candidate=candidate, directory=root, history=history or PairedDevHistory(),
            regularizer=costs or FixedCosts(), step=1, batch_size=4,
        )

    def test_disqualify_in_four_questions_with_exact_current_and_resume(self):
        old = [[1] * 9 + [0] * 3] * 2
        data = FixedRows(old, [[0] * 12] * 2)
        with TemporaryDirectory() as root:
            hist = PairedDevHistory()
            result = self.screen(data, root, hist)
            screen = result["paired_screen"]
            self.assertFalse(screen["complete"])
            self.assertEqual(screen["reason"], "validation_regression")
            self.assertEqual((screen["evaluated_requests"], screen["n_total"]), (8, 24))
            self.assertIsNone(result["candidate_hard"])
            self.assertIsNone(result["candidate_soft"])
            self.assertEqual(result["incumbent_hard"], .75)
            self.assertEqual(result["paired_selection"]["candidate"][0]["hard"], None)
            self.assertEqual([x[2] for x in data.paid[2:]], [["9", "10", "11", "0"]] * 2)
            self.assertEqual(hist.counts["1"], (2, 2))  # the unseen prefix tail contributed no zero
            self.assertEqual(hist.counts["0"], (2, 4))
            self.assertEqual(len(data.paid), 4)
            replay = self.screen(data, root)
            self.assertEqual(len(data.paid), 4)          # cached on resume
            self.assertEqual(replay["paired_screen"], screen)
            changed = self.screen(data, root, candidate="regenerated")
            self.assertNotEqual(changed["paired_screen"]["directory"], screen["directory"])
            self.assertEqual(len(data.paid), 8)

    def test_full_tie_can_be_accepted_and_repeats_make_one_vote(self):
        a, b = [1] * 8, [0] * 8
        data = FixedRows([a, b], [b, a])
        with TemporaryDirectory() as root:
            result = self.screen(data, root, costs=FixedCosts(bonus=.01))
            self.assertTrue(result["paired_screen"]["complete"])
            self.assertEqual((result["candidate_hard"], result["incumbent_hard"]), (.5, .5))
            self.assertEqual((result["paired_screen"]["n"], result["paired_screen"]["u"],
                              result["paired_screen"]["z"]), (8, 0., 0.))
            self.assertEqual(len(result["candidate_rows"]), 16)

    def test_transport_error_is_reported_and_not_added_to_difficulty(self):
        scores = [[0] * 8] * 2
        data = FixedRows(scores, scores, failure=("new", 0, "0"))
        with TemporaryDirectory() as root:
            result = self.screen(data, root)
            self.assertFalse(result["paired_screen"]["signal_valid"])
            self.assertEqual(result["paired_screen"]["history_counts"]["0"], (0, 3))

    def test_acceptance_boundary_matches_native_repeat_arithmetic(self):
        # Exhaustive tails on a small panel, including ties with a reduction
        # bonus, and floating thresholds at the next representable score.
        from math import nextafter
        n = 7
        for done in (0, 4, 7):
            for a in range(done + 1):
                for b in range(done + 1):
                    low, up = paired_bounds([a, b], done, n)
                    tails = [((a + j) / n + (b + k) / n) / 2
                             for j in range(n - done + 1) for k in range(n - done + 1)]
                    self.assertEqual((low, up), (min(tails), max(tails)))
                    for ref in (up, nextafter(up, 0.), nextafter(up, 1.)):
                        for cost, bonus in ((0, 0), (.125, .125), (0, .125), (.125, 0)):
                            any_accepted = any(t - ref >= 0 and t - ref - cost + bonus > 0 for t in tails)
                            self.assertEqual(rejection_reason(up, ref, cost, bonus) is None, any_accepted)
