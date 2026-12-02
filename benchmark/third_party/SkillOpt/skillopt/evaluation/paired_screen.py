"""Exact candidate rejection on two paired dev passes with binary scores."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from skillopt.utils import compute_score


def _valid_call(row):
    return (row.get("agent_ok") is not False and not row.get("verifier_error")
            and row.get("phase") not in {"timeout", "error"})


class PairedDevHistory:
    """Observed correct and answered counts per question, including partial sheets."""

    def __init__(self):
        self.counts = {}

    def observe(self, rows):
        for row in rows:
            if _valid_call(row):
                qid = str(row["id"])
                if row["hard"] not in (0, 1):
                    raise ValueError(f"Expected a binary score on dev question {qid}")
                correct, seen = self.counts.get(qid, (0, 0))
                self.counts[qid] = (correct + int(row["hard"]), seen + 1)

    def add_counts(self, counts):
        for qid, (correct, seen) in counts.items():
            if type(correct) is not int or type(seen) is not int or not 0 <= correct <= seen or seen <= 0:
                raise ValueError(f"Invalid saved dev history for {qid}")
            prior_correct, prior_seen = self.counts.get(qid, (0, 0))
            self.counts[qid] = (prior_correct + correct, prior_seen + seen)

    def order(self, item_ids):
        def success_rate(qid):
            correct, seen = self.counts.get(qid, (0, 1))
            return correct / seen

        return sorted(item_ids, key=success_rate)


def paired_bounds(hits, n_observed_ids, total_ids):
    """Use the native mean of the two repeat scores, including its tie rounding."""
    if (len(hits) != 2 or total_ids <= 0 or not 0 <= n_observed_ids <= total_ids
            or any(not 0 <= count <= n_observed_ids for count in hits)):
        raise ValueError("Invalid paired dev counts")
    remaining = total_ids - n_observed_ids
    lower = sum(count / total_ids for count in hits) / 2
    upper = sum((count + remaining) / total_ids for count in hits) / 2
    return lower, upper


def rejection_reason(upper, incumbent_score, penalty, bonus):
    """The native gate requires nonnegative dev gain AND strictly positive net gain."""
    delta = upper - incumbent_score
    if delta < 0.0:
        return "validation_regression"
    if delta - penalty + bonus <= 0.0:
        return "nonpositive_regularization_upper_bound"
    return None


def paired_progress(candidate_sheets, incumbent_sheets):
    """Compare observed question IDs, giving both repeats of one ID a single vote."""
    if len(candidate_sheets) != 2 or len(incumbent_sheets) != 2:
        raise ValueError("Expected two candidate and two incumbent sheets")
    ids = candidate_sheets[0].keys()
    if ids != candidate_sheets[1].keys() or any(not ids <= sheet.keys() for sheet in incumbent_sheets):
        raise ValueError("Unpaired dev observations")
    d = u = 0.0
    valid = all(_valid_call(row) for sheet in [*incumbent_sheets, *candidate_sheets] for row in sheet.values())
    for qid in ids:
        diff = sum(c[qid]["hard"] - i[qid]["hard"] for c, i in zip(candidate_sheets, incumbent_sheets)) / 2
        d += diff
        u += abs(diff)
    return {"d": d, "u": u, "n": len(ids), "z": d / math.sqrt(u) if u else 0.0, "signal_valid": valid}


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def _bind(path, value):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise ValueError(f"Cannot reuse paired dev outputs with different inputs: {path}")
    else:
        _write_json(path, value)


def _evaluate(adapter, items, skill, folder):
    results = adapter.rollout(items, skill, str(folder))
    rows = {str(row["id"]): row for row in results}
    if len(rows) != len(results) or rows.keys() != {str(item["id"]) for item in items}:
        raise ValueError(f"Unexpected, duplicate or missing paired dev answers: {folder}")
    for row in results:
        if row["hard"] not in (0, 1) or not 0 <= row["soft"] <= 1:
            raise ValueError(f"Invalid hard/soft scores in paired dev results: {folder}")
    return rows


def _score_sheets(sheets, seeds, complete):
    records = []
    for repeat, (sheet, seed) in enumerate(zip(sheets, seeds), 1):
        hard, soft = compute_score(list(sheet.values())) if complete else (None, None)
        records.append({"repeat": repeat, "seed": seed, "hard": hard, "soft": soft, "n_items": len(sheet)})
    if not complete:
        return records, None, None
    return records, sum(row["hard"] for row in records) / 2, sum(row["soft"] for row in records) / 2


def screen_paired_candidate(*, adapter, panels, incumbent, candidate, directory, history,
                            regularizer, step, batch_size=4):
    """Complete the incumbent twice; only dispatch candidate requests for the next block."""
    if len(panels) != 2 or batch_size < 1:
        raise ValueError("Expected two paired eval panels and a positive batch size")
    seeds, item_lists = zip(*panels)
    ids = [str(item["id"]) for item in item_lists[0]]
    ids2 = [str(item["id"]) for item in item_lists[1]]
    if not ids or len(set(ids)) != len(ids) or ids2 != ids:
        raise ValueError("The two repeats must contain identical unique dev IDs in source order")
    if not history.counts.keys() <= set(ids):
        raise ValueError("The dev panel has changed")
    by_id = [{str(item["id"]): item for item in items} for items in item_lists]
    penalty, bonus = regularizer.paired_screen_costs(incumbent, candidate, step)
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    signature = {
        "step": step, "batch_size": batch_size, "seeds": list(seeds),
        "panel_sha256": _digest(item_lists), "incumbent_sha256": _digest(incumbent),
        "candidate_sha256": _digest(candidate), "history_sha256": _digest(history.counts),
        "complexity_cost": penalty, "complexity_credit": bonus,
    }
    identity = root / "screen_inputs.json"
    if any(root.iterdir()) and (not identity.exists()
                                or json.loads(identity.read_text(encoding="utf-8")) != signature):
        # A restarted step can generate a different candidate. Its requests
        # must not consume the native rollout cache for the previous text.
        root = root / "attempts" / _digest(signature)
        root.mkdir(parents=True, exist_ok=True)
        identity = root / "screen_inputs.json"
        if not identity.exists() and any(root.iterdir()):
            raise ValueError(f"Unidentified paired sheets: {root}")
    _bind(identity, signature)
    repeats = [root / "repeat_01", root / "repeat_02"]
    references = [_evaluate(adapter, items, incumbent, folder / "incumbent")
                  for items, folder in zip(item_lists, repeats)]
    inc_scores, inc_hard, inc_soft = _score_sheets(references, seeds, True)
    # Merge current reference observations for ranking, but commit this step's
    # evidence only after both sides finish. Interrupted batches are resumable.
    fresh = PairedDevHistory()
    for sheet in references:
        fresh.observe(sheet.values())
    ranking = PairedDevHistory()
    ranking.add_counts(history.counts)
    ranking.add_counts(fresh.counts)
    order = ranking.order(ids)
    _bind(root / "screen_order.json", order)
    sheets = [{}, {}]
    hits = [0, 0]
    batches = []
    total = len(order)
    reason = None
    for offset in range(0, total, batch_size):
        chunk = order[offset:offset + batch_size]
        for repeat, sheet in enumerate(sheets):
            items = [by_id[repeat][qid] for qid in chunk]
            folder = repeats[repeat] / "candidate" / f"batch_{len(batches) + 1:04d}"
            rows = _evaluate(adapter, items, candidate, folder)
            sheet.update(rows)
            hits[repeat] += sum(int(row["hard"]) for row in rows.values())
            fresh.observe(rows.values())
        observed = len(sheets[0])
        lower, upper = paired_bounds(hits, observed, total)
        reason = rejection_reason(upper, inc_hard, penalty, bonus) if observed < total else None
        batches.append({"ids": chunk, "hits_by_repeat": hits.copy(), "lower": lower, "upper": upper})
        if reason:
            break
    complete = observed == total
    cand_scores, cand_hard, cand_soft = _score_sheets(sheets, seeds, complete)
    candidate_rows = []
    for folder, sheet in zip(repeats, sheets):
        rows = [sheet[qid] for qid in ids if qid in sheet]
        candidate_rows.extend(rows)
        # Native artifacts remain readable by external audit/replay tools. Actual
        # paid calls and their resume data live in the individual batch folders.
        out = folder / "candidate" / "results.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        temp = out.with_suffix(".tmp")
        temp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        temp.replace(out)
    detail = {"complete": complete, "n_ids": total, "evaluated_ids_count": observed,
              "n_total": total * 2, "evaluated_requests": 2 * observed, "lower": lower, "upper": upper,
              "directory": str(root),
              "reason": reason, "batch_size": batch_size, "complexity_cost": penalty, "complexity_credit": bonus,
              "incumbent_hard": inc_hard, "history_counts": fresh.counts,
              **paired_progress(sheets, references)}
    _write_json(root / "screen.json", {**detail, "batches": batches})
    history.add_counts(fresh.counts)
    return {"candidate_hard": cand_hard, "candidate_soft": cand_soft, "incumbent_hard": inc_hard,
            "incumbent_soft": inc_soft, "candidate_rows": candidate_rows, "paired_screen": detail,
            "paired_selection": {"repeats": 2, "candidate": cand_scores, "incumbent": inc_scores,
                                 "candidate_mean": {"hard": cand_hard, "soft": cand_soft},
                                 "incumbent_mean": {"hard": inc_hard, "soft": inc_soft, "gate_score": inc_hard}}}
