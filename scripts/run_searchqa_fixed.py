"""Run fixed-split SkillEvoReg with Chat CCV and hosted embeddings."""
import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
HOST = ROOT / "benchmark/third_party/SkillOpt"
DRIVER = ROOT / "benchmark/scripts/run_skillopt.py"
DEFAULT_SPLIT = Path("/mnt/sdd3/xuancheng/code/github/SkillOpt/data/searchqa_split")
QA_BENCHMARKS = ("searchqa", "triviaqa", "hotpotqa")
SPLIT_COUNTS = {
    "searchqa": (400, 200, 1400),
    "triviaqa": (1600, 200, 1000),
    "hotpotqa": (1600, 200, 1000),
    "bird": (834, 200, 500),
}
BIRD_SPLIT = Path("/mnt/sdd3/xuancheng/code/github/SkillOpt/data/bird_split")
BIRD_DATABASES = Path("/mnt/sdd3/xuancheng/code/github/bird-text-to-sql-260820/data_dev/dev_databases")
sys.path.insert(0, str(HOST))
from skillopt.config import load_config

LIMITS = {role: f"{role.upper()}_OPENAI_COMPATIBLE_MAX_TOKENS" for role in ("target", "optimizer")}


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def required(name):
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"Missing {name}")
    return value


def checked_splits(base, benchmark="searchqa", db_root=None):
    manifest_dir = ROOT / "data/manifests"
    # Each release fingerprint covers every byte, including row order and gold answers.
    if benchmark != "searchqa":
        hashes = json.loads((manifest_dir / f"{benchmark}_fixed.json").read_text())
    result = {}
    db_ids = set()
    for split, count in zip(("train", "val", "test"), SPLIT_COUNTS[benchmark]):
        path = base / split / "items.json"
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        rows = json.loads(data)
        ids = [str(row["id"]) for row in rows]
        if benchmark == "searchqa":
            manifest = manifest_dir / f"benchmark__third_party__SkillOpt__data__searchqa_split__{split}__items.json"
            reference = json.loads(manifest.read_text())
            matches = digest == reference["source_sha256"] and ids == reference["task_ids"]
        else:
            matches = digest == hashes[split]
        if not matches or len(ids) != count or len(set(ids)) != count:
            name = {"searchqa": "SearchQA", "hotpotqa": "HotpotQA", "triviaqa": "TriviaQA", "bird": "BIRD"}[benchmark]
            raise ValueError(f"{name} {split} differs from the fixed split: {path}")
        if benchmark == "bird":
            db_ids.update(row["db_id"] for row in rows)
        result[split] = {"count": count, "sha256": digest, "path": str(path)}
    for db_id in sorted(db_ids):
        path = db_root / db_id / f"{db_id}.sqlite"
        with path.open("rb") as database:
            if database.read(16) != b"SQLite format 3\x00":
                raise ValueError(f"Invalid SQLite database: {path}")
    return result


def checked_bird_splits(base, db_root):
    return checked_splits(base, "bird", db_root)


def build_config(split_dir, train_dir, smoke, early_stop=None, *, benchmark="searchqa", db_root=None):
    model = required("OPENAI_COMPATIBLE_MODEL")
    workers = int(required("SKILLOPT_WORKERS"))
    limits = {role: int(required(env)) for role, env in LIMITS.items()}
    if min(workers, *limits.values()) < 1:
        raise ValueError("Workers and token limits must be positive")
    config = load_config(str(ROOT / "configs/skillopt" / benchmark / "skillevoreg.yaml"))
    if db_root is not None:
        config["env"]["db_root"] = str(db_root)
    config["model"].update(optimizer=model, target=model, rewrite_max_completion_tokens=limits["optimizer"])
    config["env"].update(split_dir=str(split_dir), out_root=str(train_dir), workers=workers,
                         analyst_workers=workers, max_completion_tokens=limits["target"])
    config["gradient"]["analyst_workers"] = workers
    config["regularization"].update(ccv_provider="openai_chat", ccv_attacker_model=model,
                                    ccv_max_completion_tokens=limits["optimizer"],
                                    embedding_model=required("EMBEDDING_MODEL"))
    # Per-step paired selection stays enabled. The optional reporting hook executes test every epoch.
    config["evaluation"].update(epoch_end_eval_script="", eval_test=False)
    if early_stop is not None:
        if early_stop not in {"mild", "rho050", "rho075"}:
            raise ValueError(f"Unknown early-stop mode {early_stop}")
        config["evaluation"].update(
            selection_early_stop=True, selection_early_stop_batch=4,
            train_early_stop=early_stop != "mild",
            train_early_stop_rho=0.5 if early_stop == "rho050" else 0.75,
            train_early_stop_delta=0.5, train_early_stop_k=3,
            train_early_stop_min_steps=10, train_early_stop_lambda=0.6,
        )
    if smoke:
        config["train"].update(num_epochs=1, steps_per_epoch=1, batch_size=4)
        config["evaluation"]["sel_env_num"] = 12 if early_stop else 4
    return config


def select_delivery(stats, epochs, steps_per_epoch, train_dir, *, stop_step=None):
    planned = epochs * steps_per_epoch
    if stop_step is not None and (type(stop_step) is not int or not 1 <= stop_step < planned):
        raise RuntimeError("Invalid training stop step")
    last = planned if stop_step is None else stop_step
    expected_epochs = math.ceil(last / steps_per_epoch)
    if [row["epoch"] for row in stats] != list(range(1, expected_epochs + 1)):
        raise RuntimeError("Missing or incomplete epoch validation records")
    for row in stats:
        start = (row["epoch"] - 1) * steps_per_epoch + 1
        end = min(row["epoch"] * steps_per_epoch, last)
        if row["steps"] != list(range(start, end + 1)) or not math.isfinite(row["current_score_at_epoch_end"]):
            raise RuntimeError("Missing or incomplete epoch validation records")
    winner = max(stats, key=lambda row: row["current_score_at_epoch_end"])
    step = winner["steps"][-1]
    path = train_dir / "skills" / f"skill_v{step:04d}.md"
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"epoch": winner["epoch"], "step": step, "dev_score": winner["current_score_at_epoch_end"],
            "skill": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def run_phase(args, env, out, phase):
    proc_env = dict(env,
                    SKILLEVOREG_CHAT_AUDIT_PATH=str(out / f"{phase}_llm.jsonl"),
                    SKILLEVOREG_EMBEDDING_AUDIT_PATH=str(out / f"{phase}_embedding.jsonl"))
    subprocess.run([sys.executable, "-Bu", *map(str, args)], env=proc_env, cwd=ROOT, check=True)


def read_audit(out, phase, config):
    llm = {"calls": 0, "errors": 0, "truncated": 0, "missing_usage": 0,
           "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    limits = {"target": config["env"]["max_completion_tokens"],
              "optimizer": config["model"]["rewrite_max_completion_tokens"]}
    roles = {}
    with (out / f"{phase}_llm.jsonl").open() as rows:
        for line in rows:
            row = json.loads(line)
            role = row["role"]
            if (row["api"] != "chat" or row["deployment"] != config["model"]["target"]
                    or type(row.get("max_tokens")) is not int or row["max_tokens"] != limits[role]):
                raise RuntimeError(f"Unexpected request model, API or token limit in {phase}")
            llm["calls"] += 1
            if row["status"] != "success":
                llm["errors"] += 1
                continue
            roles[role] = roles.get(role, 0) + 1
            llm["truncated"] += int(row.get("finish_reason") == "length")
            llm["missing_usage"] += int(row.get("missing_usage", False))
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                llm[key] += row[key]
    emb = {"calls": 0, "errors": 0, "missing_usage": 0, "total_tokens": 0}
    path = out / f"{phase}_embedding.jsonl"
    if path.is_file():
        with path.open() as rows:
            for line in rows:
                row = json.loads(line)
                emb["calls"] += 1
                if row.get("error"):
                    emb["errors"] += 1
                    continue
                count = (row.get("usage") or {}).get("total_tokens")
                if count is None:
                    emb["missing_usage"] += 1
                else:
                    emb["total_tokens"] += count
    return {"llm": llm, "successful_calls_by_role": roles, "embedding": emb}


def main(benchmark="searchqa"):
    bird = benchmark == "bird"
    parser = argparse.ArgumentParser(description="Run fixed BIRD with SkillEvoReg." if bird
                                     else "Run a fixed QA benchmark with SkillEvoReg.")
    if not bird:
        parser.add_argument("--benchmark", choices=QA_BENCHMARKS, default=benchmark)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="One small train/dev step; no test inference")
    group.add_argument("--full", action="store_true", help="Full training budget and one final frozen test")
    parser.add_argument("--early-stop", choices=("mild", "rho050", "rho075"),
                        help="Screen paired dev in blocks of four IDs; rho modes also enable adaptive training stop.")
    parser.add_argument("--split-dir", type=Path, help="Directory containing the fixed train/val/test splits")
    if bird:
        parser.add_argument("--db-root", type=Path, default=BIRD_DATABASES,
                            help="Read-only BIRD databases under <db_id>/<db_id>.sqlite")
    parser.add_argument("--output-root", type=Path, help="Parent for fresh model- and time-stamped run directories")
    args = parser.parse_args()
    for name in ("OPENAI_COMPATIBLE_API_KEY", "OPENAI_COMPATIBLE_BASE_URL",
                 "EMBEDDING_API_KEY", "EMBEDDING_BASE_URL"):
        required(name)
    if not bird:
        benchmark = args.benchmark
    default_split = BIRD_SPLIT if bird else DEFAULT_SPLIT.parent / f"{benchmark}_split"
    split_dir = (args.split_dir or default_split).resolve()
    db_root = args.db_root.resolve() if bird else None
    splits = checked_splits(split_dir, benchmark, db_root)
    mode = "check" if args.check else "original"
    if args.early_stop:
        mode = f"check_{args.early_stop}" if args.check else args.early_stop
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", required("OPENAI_COMPATIBLE_MODEL"))
    run_kind = "verification" if args.check else "original"
    parent = args.output_root or Path.home() / f"{benchmark}-{run_kind}-runs"
    out = parent.resolve() / f"skillevoreg_{slug}_{datetime.now():%Y%m%d_%H%M%S_%f}_{mode}"
    train_dir = out / "train"
    config = build_config(split_dir, train_dir, args.check, early_stop=args.early_stop,
                          benchmark=benchmark, db_root=db_root)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, [HOST, ROOT])),
               SKILLEVOREG_OPENAI_COMPATIBLE="1", PYTHONDONTWRITEBYTECODE="1")
    out.mkdir(parents=True, exist_ok=False)
    print(f"Run directory: {out}", flush=True)
    cfg = out / "effective_config.yaml"
    cfg.write_text(yaml.safe_dump(config, sort_keys=False))
    revision = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    manifest = {"commit": revision, "mode": mode, "splits": splits,
                "model": config["model"]["target"], "embedding_model": config["regularization"]["embedding_model"],
                "chat_url": env["OPENAI_COMPATIBLE_BASE_URL"], "embedding_url": env["EMBEDDING_BASE_URL"]}
    if benchmark != "searchqa":
        manifest["benchmark"] = benchmark
    if bird:
        manifest["db_root"] = str(db_root)
    save(out / "manifest.json", manifest)

    phases = {}
    if args.check and benchmark == "searchqa":
        # These checks never consume a test prediction. Use the same provider as the native trainer.
        run_phase([ROOT / "scripts/check_searchqa_ccv.py", "--config", cfg,
                   "--out-root", out / "ccv_check"], env, out, "ccv_check")
        phases["ccv_check"] = read_audit(out, "ccv_check", config)
        if set(phases["ccv_check"]["successful_calls_by_role"]) != set(LIMITS):
            raise RuntimeError("The CCV check did not exercise both real model roles")
        smoke_usage = phases["ccv_check"]
        if (not smoke_usage["embedding"]["calls"] or smoke_usage["llm"]["truncated"]
                or smoke_usage["llm"]["missing_usage"] or smoke_usage["embedding"]["missing_usage"]):
            raise RuntimeError("Incomplete service verification; see CCV and provider logs")
        save(out / "phase_token_usage.json", phases)

    run_phase([DRIVER, "train", "--config", cfg], env, out, "train_dev")
    phases["train_dev"] = read_audit(out, "train_dev", config)
    train = json.loads((train_dir / "summary.json").read_text())
    plan = config["train"]["num_epochs"] * config["train"]["steps_per_epoch"]
    stop = train.get("train_early_stop") or {}
    stop_step = None
    if stop.get("stopped"):
        stop_step = stop["step"]
        if (not config["evaluation"].get("train_early_stop")
                or stop.get("planned_steps") != plan or stop_step != train["total_steps"]
                or stop_step < max(config["evaluation"]["train_early_stop_min_steps"],
                                   math.ceil(config["evaluation"]["train_early_stop_rho"] * plan))):
            raise RuntimeError("Unexpected stop in native training summary")
    elif train["total_steps"] != plan:
        raise RuntimeError("Training ended without a confirmed early stop")
    delivery = select_delivery(train["epoch_stats"], config["train"]["num_epochs"],
                               config["train"]["steps_per_epoch"], train_dir, stop_step=stop_step)
    save(out / "delivery.json", delivery)
    save(out / "phase_token_usage.json", phases)
    report = {"mode": mode, "steps": train["total_steps"], "delivery": delivery}
    if args.early_stop:
        report.update(planned_steps=plan, early_stop_mode=args.early_stop, train_early_stop=stop,
                      screening_summary=train["screening_summary"])
    if args.full:
        test_dir = out / "test"
        run_phase([DRIVER, "eval", "--config", cfg, "--split", "valid_unseen",
                   "--skill", delivery["skill"], "--out_root", test_dir], env, out, "test")
        test = json.loads((test_dir / "eval_summary.json").read_text())
        results = [json.loads(line) for line in (test_dir / "results.jsonl").read_text().splitlines()]
        ids = {str(row["id"]) for row in results}
        expected = {str(row["id"]) for row in json.loads((split_dir / "test/items.json").read_text())}
        count = splits["test"]["count"]
        if test["n_items"] != count or len(results) != count or ids != expected:
            raise RuntimeError(f"Final test did not cover all {count:,} fixed IDs exactly once")
        if bird:
            if any(row.get("hard") not in (0, 1) for row in results):
                raise RuntimeError("BIRD test returned a nonbinary execution score")
            metrics = {"ex": sum(row["hard"] for row in results) / count}
            if not math.isclose(metrics["ex"], test["hard"], abs_tol=1e-6):
                raise RuntimeError("BIRD test summary disagrees with the individual EX scores")
        else:
            metrics = {"em": test["hard"], "f1": test["soft"]}
        report["test"] = {"n_items": len(results), **metrics,
                          "failed": sum(row.get("agent_ok") is False for row in results)}
        phases["test"] = read_audit(out, "test", config)
        save(out / "phase_token_usage.json", phases)
    save(out / "summary.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
