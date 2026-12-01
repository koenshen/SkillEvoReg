"""Replay completed original SearchQA steps on the recorded answers, without API calls."""
import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmark/third_party/SkillOpt"))

from skillopt.evaluation.paired_progress import observe_progress
from skillopt.evaluation.paired_screen import (
    PairedDevHistory, paired_bounds, paired_progress, rejection_reason,
)


def read_sheet(path, panel):
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    sheet = {str(row["id"]): row for row in rows}
    if len(rows) != len(panel) or sheet.keys() != set(panel):
        raise ValueError(f"Incomplete or duplicate question IDs: {path}")
    return sheet


def recorded_cost(rows):
    tokens = calls = missing = 0
    for row in rows:
        calls += 1
        amount = (row.get("usage") or {}).get("total_tokens")
        if row.get("provider_usage_available") is False or type(amount) is not int or amount < 0:
            missing += 1
        else:
            tokens += amount
    return {"question_responses": calls, "known_llm_tokens": tokens, "unpriced_responses": missing}


def replay_step(directory, record, panel, history):
    root = directory / f"steps/step_{record['step']:04d}/selection_eval_paired"
    sheets = {
        role: [read_sheet(root / f"repeat_{rep:02d}" / role / "results.jsonl", panel) for rep in (1, 2)]
        for role in ("incumbent", "candidate")
    }
    incumbent, candidate = sheets["incumbent"], sheets["candidate"]
    incumbent_em = sum(sum(r["hard"] for r in sheet.values()) / len(panel) for sheet in incumbent) / 2
    candidate_em = sum(sum(r["hard"] for r in sheet.values()) / len(panel) for sheet in candidate) / 2
    if not (math.isclose(incumbent_em, record["incumbent_selection_hard"], abs_tol=1e-12)
            and math.isclose(candidate_em, record["selection_hard"], abs_tol=1e-12)):
        raise ValueError(f"Stored sheets disagree with original step {record['step']} scores")
    decision = record["skillevoreg"]["decision"]
    cost = decision["complexity_cost"]
    bonus = decision["complexity_bonus"] * decision["complexity_reduction"]
    expected = decision["accepted"]

    for sheet in incumbent:
        history.observe(list(sheet.values()))
    order = history.order(panel)
    hits = [0, 0]
    for start in range(0, len(order), 4):
        end = min(start + 4, len(order))
        for i, sheet in enumerate(candidate):
            hits[i] += sum(int(sheet[q]["hard"]) for q in order[start:end])
        _, upper = paired_bounds(hits, end, len(order))
        reason = rejection_reason(upper, incumbent_em, cost, bonus)
        if reason is not None:
            break

    accepted = reason is None and end == len(panel)
    if accepted != expected:
        raise ValueError(f"Step {record['step']}: replay accepted={accepted}, original accepted={expected}")
    observed = [{q: sheet[q] for q in order[:end]} for sheet in candidate]
    for sheet in observed:
        history.observe(list(sheet.values()))
    signal = paired_progress(observed, incumbent)
    return {
        "step": record["step"], "original_action": record["action"], "matches_original": True,
        "candidate_ids_evaluated": end, "candidate_ids_total": len(panel), "reason": reason,
        "candidate_saved": recorded_cost(sheet[q] for sheet in candidate for q in order[end:]),
        "candidate_full": recorded_cost(row for sheet in candidate for row in sheet.values()),
        "z": signal["z"], "signal_valid": signal["signal_valid"],
    }


def replay(root):
    directory = root / "train"
    cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if not (cfg["env"] == "searchqa" and cfg["gate_metric"] == "hard"
            and cfg["paired_selection_repeats"] == 2 and cfg["regularization_step_local_pipeline"]
            and not cfg.get("selection_early_stop")):
        raise ValueError("Expected the original fixed SearchQA run with two complete paired dev repeats")
    # Parallel rollouts append scores in completion order. Use the canonical manifest order for ties.
    source = ROOT / "data/manifests/benchmark__third_party__SkillOpt__data__searchqa_split__val__items.json"
    ids = json.loads(source.read_text(encoding="utf-8"))["task_ids"]
    panel = ids[:cfg.get("sel_env_num") or len(ids)]
    history = PairedDevHistory()
    history.observe(list(read_sheet(directory / "selection_eval_baseline/results.jsonl", panel).values()))
    archive = directory / "history.json"
    entries = json.loads(archive.read_text(encoding="utf-8")) if archive.exists() else []
    planned = cfg["num_epochs"] * cfg["steps_per_epoch"]
    states = {0.5: None, 0.75: None}
    ledger = root / "train_dev_llm.jsonl"
    # The original provider ledger has timestamps but no training-step identifiers.
    # A terminal transport error cannot be assigned from completion order alone.
    timing_note = None
    if ledger.is_file():
        with ledger.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.endswith("\n"):
                    continue  # A running job may still be appending an event.
                event = json.loads(line)
                if event.get("status") == "error" and not event.get("will_retry"):
                    timing_note = "Unattributed terminal API failure in original ledger; training-stop timing withheld."
                    break
    else:
        timing_note = "Missing original API ledger; training-stop timing withheld."
    rows = []
    for step, record in enumerate(entries, 1):
        if record["step"] != step:
            raise ValueError(f"Non-contiguous original history at step {step}")
        if record.get("paired_selection"):
            row = replay_step(directory, record, panel, history)
        elif record["action"].startswith("skip"):
            row = {"step": step, "original_action": record["action"], "z": 0.0, "signal_valid": True}
        else:
            raise ValueError(f"Missing original paired gate at step {step}")
        rollout = directory / f"steps/step_{step:04d}/rollout/results.jsonl"
        if rollout.exists():
            with rollout.open(encoding="utf-8") as stream:
                row["signal_valid"] = row["signal_valid"] and all(
                    json.loads(line).get("agent_ok", True) for line in stream if line.strip()
                )
        else:
            timing_note = f"Missing training rollout at step {step}; training-stop timing withheld."
        rows.append(row)
        if timing_note:
            continue
        for rho, previous in states.items():
            if previous and previous["stopped"]:
                continue
            states[rho] = observe_progress(previous, step=step, planned_steps=planned,
                                           rho=rho, z=row["z"], valid=row["signal_valid"])
    return {
        "source": str(root.resolve()), "completed_steps": len(entries), "planned_steps": planned,
        "scope": "Original recorded answers only; suppressed scores are not fed into future edits.",
        "steps": rows, "training_stop_state": states if timing_note is None else None,
        "training_stop_timing_note": timing_note,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path, help="Run directory containing train/config.json")
    args = parser.parse_args()
    print(json.dumps(replay(args.run_directory), ensure_ascii=False, indent=2))
