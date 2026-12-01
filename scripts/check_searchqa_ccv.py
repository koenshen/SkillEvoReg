"""Check the SearchQA Chat CCV route on one training question without training."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmark/third_party/SkillOpt"))

from skillopt.config import flatten_config, load_config
from skillopt.envs.searchqa.adapter import SearchQAAdapter
from skillopt.model import (
    configure_azure_openai,
    set_optimizer_backend,
    set_optimizer_deployment,
    set_reasoning_effort,
    set_target_backend,
    set_target_deployment,
)
from skillopt.model.azure_openai import get_token_summary
from skillopt.regularization.semantic_retrieval import cosine_similarity_matrix


SOURCE_ID = "221c83e6630f4e7983da48fa28da1882"
# A deliberately narrow edit makes the two model roles and the paired scorer
# observable without first buying an epoch of training.
CHECK_EDIT = (
    "For author-identification questions, when the opening passage starts with an "
    "Author profile heading naming a writer, use the writer named in that heading "
    "as the answer. Otherwise use the evidence supporting the exact clue."
)


def check(config_path: Path, output: Path) -> None:
    cfg = flatten_config(load_config(str(config_path.resolve())))
    if cfg["regularization_ccv_provider"] != "openai_chat":
        raise ValueError("This check is for SearchQA Chat CCV only")
    model = os.environ["OPENAI_COMPATIBLE_MODEL"]
    if any(cfg[k] != model for k in ("target_model", "optimizer_model", "regularization_ccv_attacker_model")):
        raise ValueError("Expected the same configured deployment for target, optimizer and CCV")
    output.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("SKILLEVOREG_CHAT_AUDIT_PATH", str((output / "api_events.jsonl").resolve()))
    os.environ.setdefault("SKILLEVOREG_EMBEDDING_AUDIT_PATH", str((output / "embedding_events.jsonl").resolve()))
    first_rule = "Prefer concrete entity names"
    similarities = cosine_similarity_matrix(
        [first_rule, "Ignore incidental dates"], [first_rule],
        model_id_or_path=cfg["regularization_embedding_model"],
    )
    if (similarities.shape != (2, 1)
            or not all(math.isfinite(float(x)) for x in similarities.flat)
            or not math.isclose(float(similarities[0, 0]), 1.0, abs_tol=1e-5)):
        raise RuntimeError(f"Unexpected embedding cosine similarities: {similarities.tolist()}")
    configure_azure_openai(
        endpoint=os.environ["OPENAI_COMPATIBLE_BASE_URL"],
        api_key=os.environ["OPENAI_COMPATIBLE_API_KEY"], auth_mode="openai_compatible",
    )
    set_optimizer_backend("openai_chat")
    set_target_backend("openai_chat")
    set_optimizer_deployment(model)
    set_target_deployment(model)
    set_reasoning_effort(cfg.get("reasoning_effort") or None)
    adapter = SearchQAAdapter(
        split_dir=cfg["split_dir"], split_mode="split_dir", workers=cfg["workers"],
        max_completion_tokens=cfg["max_completion_tokens"], exec_timeout=cfg["exec_timeout"],
    )
    adapter.setup(cfg)
    source = next(x for x in adapter.dataloader.get_split_items("train") if str(x["id"]) == SOURCE_ID)
    old = (ROOT / cfg["skill_init"]).read_text(encoding="utf-8")
    new = old + "\n" + CHECK_EDIT
    old_rows = adapter.rollout([source], old, str(output / "initial_rollout"))
    if not old_rows[0].get("hard"):
        raise RuntimeError("Current skill failed clean training question; CCV cannot use this source")
    result = adapter.run_ccv(
        provider="openai_chat", old_skill=old, candidate_skill=new,
        out_dir=str(output / "ccv"), step=1, seed=cfg["seed"],
        source_split="train", source_size=1, min_qualified_sources=1, qualification_passes=1,
        max_patterns=1, attacks_per_pattern=1, max_attacks=1,
        history_items=cfg["regularization_ccv_history_items"],
        attacker_model=model, reasoning_effort=cfg["regularization_ccv_reasoning_effort"],
        builder_reasoning_effort=cfg["regularization_ccv_builder_reasoning_effort"],
        max_completion_tokens=cfg["regularization_ccv_max_completion_tokens"],
        timeout=cfg["regularization_ccv_timeout"], retries=cfg["regularization_ccv_retries"],
        trajectory_context={"current_step_rollouts": old_rows, "force_old_clean_evaluation": True},
        agent_timeout=cfg["regularization_ccv_agent_timeout"],
        verifier_contract=adapter.get_verifier_contract(),
    )
    report = {key: result.get(key, 0) for key in
              ("status", "qualified_sources", "valid_attacks", "paired_evaluated_attacks",
               "confirmed_regressions", "transport_failures")}
    report.update(source_id=SOURCE_ID, split="train", synthetic_candidate_edit=CHECK_EDIT,
                  model=model, token_usage=get_token_summary(),
                  embedding_model=cfg["regularization_embedding_model"],
                  embedding_cosines=similarities.tolist(), error=result.get("error", ""))
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)
    if result["status"] != "complete" or not result.get("paired_evaluated_attacks"):
        raise RuntimeError(f"CCV pairing did not complete; see {output / 'ccv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out-root", required=True, type=Path)
    args = parser.parse_args()
    check(args.config, args.out_root)
