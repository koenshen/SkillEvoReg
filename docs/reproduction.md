# Running experiments

Run commands from the repository root. Set `OPENAI_API_KEY`,
`OPENAI_BASE_URL` and, for local embedding retrieval,
`SKILLEVOREG_EMBEDDING_MODEL_PATH` as shown in `.env.example`.
Install the corresponding requirements in a separate environment for each host.
The launcher selects the appropriate bundled Harbor runtime.

## SkillOpt

SpreadsheetBench, SearchQA and LiveMath each provide baseline and SkillEvoReg:

```bash
python scripts/run.py skillopt spreadsheet baseline --execute
python scripts/run.py skillopt spreadsheet skillevoreg --execute
python scripts/run.py skillopt searchqa baseline --execute
python scripts/run.py skillopt searchqa skillevoreg --execute
python scripts/run.py skillopt livemath baseline --execute
python scripts/run.py skillopt livemath skillevoreg --execute
```

Use `--cfg-options` for native configuration overrides. The native trainer
stores checkpoints and runtime state under the configured output root.
Do not share output directories between methods.

For frozen evaluation, add
`--evaluate --skill /path/to/skill.md --split test`.
Each invocation gets a new evaluation directory. To resume the same independent
observation, add `--eval-repeat 1`; another repeat index selects another directory.
`--eval-out-root /path/to/evaluation` selects an explicit output directory.
Existing results are reused only when the skill and evaluation identity match;
unmarked results and training directories are rejected. API credentials and the
base URL come from the environment; the distributed configs do not pin a provider.
The generic checkpoint-replicate helper is
`benchmark/scripts/run_reusable_checkpoint_replicates.py`; pass explicit
configuration, skill and training-root paths. Epoch-end delivery selects the
epoch with the highest recorded validation score, using the earlier epoch on ties.

## SkillEvolBench

Run a complete first-pass learning anchor, then export it:

```bash
python scripts/run.py evol anchor --run-id anchor --execute
PYTHONPATH=benchmark/third_party/SkillEvolBench python benchmark/third_party/SkillEvolBench/scripts/export_learning_anchor.py \
  --source-run benchmark/third_party/SkillEvolBench/workspace/runs/anchor \
  --output-dir benchmark/runtime/shared_anchor
```

The anchor contains all 90 first-pass T1--T3 learning records and per-environment
libraries. Keep the completed source run alongside its export. All three
conditions use this same first-pass state:

```bash
python scripts/run.py evol baseline --anchor benchmark/runtime/shared_anchor --repeat 1 --execute
python scripts/run.py evol twopass --anchor benchmark/runtime/shared_anchor --run-id twopass --execute
python scripts/run.py evol skillevoreg --anchor benchmark/runtime/shared_anchor --run-id skillevoreg --execute
```

The baseline command only freezes and evaluates the anchor's source libraries
on T4--T6 and T1--T3 replay (90 tasks per block). It does not train again.
Use `--repeat 2` for its second independent frozen evaluation. Both second-pass
commands load the same exported libraries; the launcher verifies that their
persistent contents match the first-pass source before starting.

All environments follow the native serial schedule. Frozen evaluation requires
an explicitly supplied completed run:

```bash
python scripts/evaluate_evol.py --source /path/to/completed_run --method regularization --block t4-t6 --execute
python scripts/evaluate_evol.py --source /path/to/completed_run --method regularization --block t1-t3 --execute
```

Use `baseline` or `noreg` for the other methods. The two blocks evaluate
T4--T6 and T1--T3 replay respectively. `--repeat` selects an independent
evaluation output label.

## ContinualSkillBench

Domains: `math`, `finance`, `law`, `healthcare`, `office`.

```bash
python scripts/run.py continual law baseline train --execute
python scripts/run.py continual law regularization train --execute
```

Export the step-50 libraries with
`benchmark/scripts/build_continual_<domain>_frozen_libraries.py`.
Math requires `--baseline-source` pointing to the step-50 state archive and
`--regularization-source` pointing to the step-50 final JSON. Other domains
require `--baseline-job` and `--regularization-job`.

Evaluate tasks 51--100 with the frozen step-50 library:

```bash
python scripts/run.py continual law baseline test --frozen-library /path/to/baseline_step050 --execute
python scripts/run.py continual law regularization test --frozen-library /path/to/regularization_step050 --execute
```

The frozen evaluator uses independent task sessions, skill-priority instructions,
immutable skills and the full-output judge. Math's configured learning sequence
contains 100 tasks; use its step-50 state for the 50/50 protocol. The other
domain training configurations contain tasks 1--50.

For two independent test observations, reuse the same frozen configuration and
library with a different `--run-name` for each observation; average their scores.

For checkpoint recovery, supply `--checkpoint /path/to/complete_checkpoint`
and a fresh `--run-name`. The preparation helper
`benchmark/scripts/prepare_continual_resume.py` additionally checks checkpoint
format and protocol identity.

## Fixed SearchQA with DeepSeek and SiliconFlow

Run from the SkillEvoReg repository on the CPU host. The model clients,
SearchQA scoring and regularized trainer all come from this checkout.
Install the author's SkillOpt-host requirements into the private environment:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements/skillopt.txt
```

Export `OPENAI_COMPATIBLE_API_KEY` and `EMBEDDING_API_KEY` in the launch
environment. The remaining settings for the comparison are:

```bash
export OPENAI_COMPATIBLE_BASE_URL=https://tokenhub.sensetime.com/v1
export OPENAI_COMPATIBLE_MODEL=deepseek-v4.1-flash-1017/huoshan_L/sfc
export TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export SKILLOPT_WORKERS=24
export EMBEDDING_BASE_URL=https://api.siliconflow.cn/v1/embeddings
export EMBEDDING_MODEL=BAAI/bge-m3

.venv/bin/python -Bu scripts/run_searchqa_fixed.py --check
```

The check verifies the published fingerprints of the 400/200/1,400
train/dev/test files at `/mnt/sdd3/xuancheng/code/github/SkillOpt/data/searchqa_split`.
It exercises both CCV roles and the paired answer verifier using a training
question with an explicit synthetic edit, checks the embedding service, and
runs one native training step with four training and four dev questions. Its
model calls use training and dev data only. Verification artifacts have their
own model- and time-stamped directory under `~/searchqa-verification-runs/`.

For a separate full experiment, the command is
`.venv/bin/python -Bu scripts/run_searchqa_fixed.py --full`. It runs the
author's eight epochs of ten steps with dropout, local edits, CCV and paired
full-dev scoring. The two CCV roles use the author's prompts and the
Chat Completions client; the verifier still constructs and grades the paired
inputs. Local edit retrieval uses the remote BGE-M3 model and the native
0.75 cosine threshold. The initial and per-epoch test calls are disabled.
After training the highest epoch-end incumbent validation score selects
the checkpoint (earliest epoch wins a tie). Its single frozen 1,400-question
test reports EM, F1 and failures. Fresh full runs go under
`~/searchqa-original-runs/`. The run directory contains the resolved config,
split fingerprints, checkpoint identity, per-request audits and
`phase_token_usage.json` with separate LLM and embedding costs by phase.

### Fixed SearchQA early-stop variants

The default `--full` protocol above is the unchanged 80-step comparator.
In a separate checkout of the new revision, use the same environment, model
limits, embedding model, 24 workers and fixed split:

```bash
.venv/bin/python -Bu scripts/run_searchqa_fixed.py --check --early-stop rho050
.venv/bin/python -Bu scripts/run_searchqa_fixed.py --full --early-stop mild
.venv/bin/python -Bu scripts/run_searchqa_fixed.py --full --early-stop rho075
.venv/bin/python -Bu scripts/run_searchqa_fixed.py --full --early-stop rho050
```

Each command creates a distinct model- and time-stamped directory labeled with
its mode. The check is one small training step with 12 dev questions and no
test calls. Each full variant starts from the original initial skill and sees
only observations made within that run. The 8-epoch/80-step regularization
and dropout schedules remain in effect even if training stops early.

For each proposed final edit, the incumbent answers the whole dev set twice.
Historical per-ID EM, including the fresh incumbent answers, orders the
candidate's panel from hardest to easiest (manifest order breaks ties).
Both independent candidate repeats evaluate the same four IDs per block.
The screen stops only when the candidate's optimistic EM would be below the
incumbent, or the optimistic improvement minus complexity cost plus the
simplification bonus would still be nonpositive. Potential winners complete
both repeats. A pruned edit contributes only its observed answers to history;
subsequent reflection receives its score bounds rather than an invented
exact score. This preserves the decision on the recorded answers, but can
change later proposals.

Training stop uses one observation per step, with the two repeat EMs averaged
per common question. The CUSUM drift is 0.5, patience is three zero-CUSUM
steps, the minimum length is ten steps, and the reported EMA weight is 0.6.
A transport failure invalidates that progress observation. On a full
80-step run the earliest stops are step 40 (rho050) and step 60 (rho075).
A confirmed mid-epoch stop adds its checkpoint to the completed epoch-end
candidates; exact incumbent dev scores select the winner, with earlier ties
preferred. Each full run tests that winner once. The existing
`train_dev.llm.total_tokens` and `train_dev.embedding.total_tokens` fields in
`phase_token_usage.json` retain their original meanings.

For each screened step, `train/steps/step_NNNN/step_record.json` stores
`paired_screen`, including its on-disk directory, counts, EM bounds and stop
reason. The screen directory holds the frozen order, per-block bounds and
repeat answer sheets. Root `summary.json` contains `screening_summary`
(requests issued and omitted), the delivery checkpoint, and the realized
training stop. To replay only completed steps of a separate original run
against the archived answers and their recorded usage, run:

```bash
.venv/bin/python -B scripts/replay_searchqa_early_stop.py /absolute/path/to/original_run
```

## Fixed BIRD with SkillEvoReg

Run these commands from this repository on the CPU, using its uv environment and
the DeepSeek and SiliconFlow environment variables in the fixed SearchQA section.
The BIRD runner accepts `--split-dir`, `--db-root` and `--output-root`.
Defaults use the fixed splits in
`/mnt/sdd3/xuancheng/code/github/SkillOpt/data/bird_split` and read-only
SQLite databases in
`/mnt/sdd3/xuancheng/code/github/bird-text-to-sql-260820/data_dev/dev_databases`.
All training, inference and scoring code comes from this SkillEvoReg checkout.

```bash
# Small train/dev check using the configured services
.venv/bin/python -Bu scripts/run_bird_fixed.py --check

# Each command below starts one independent full run
.venv/bin/python -Bu scripts/run_bird_fixed.py --full
.venv/bin/python -Bu scripts/run_bird_fixed.py --full --early-stop mild
.venv/bin/python -Bu scripts/run_bird_fixed.py --full --early-stop rho075
.venv/bin/python -Bu scripts/run_bird_fixed.py --full --early-stop rho050
```

The split contains 834 training, 200 dev and 500 test questions. One epoch has
20 batches of 40 and one of 34. The full budget is 8 epochs (168 steps).
The original mode evaluates the candidate and incumbent on two full dev passes.
All three early-stop modes evaluate the incumbent in full and screen candidates
on the hardest dev questions first, in blocks of four different IDs on both
passes. The mild mode retains the full training budget. Training early stop can
first trigger at step 126 for `rho075` or 84 for `rho050`, subject to the
native no-progress rule.

All modes use the same training-only counterexample check. A change to the
candidate skill can motivate adding one verified schema note to a training
prompt. Both skills must solve the unmodified source; on the modified prompt
the incumbent must still pass and the candidate fail to record a regression.
A confirmed regression feeds the existing local edit before dev selection.
The predicted failure is a hypothesis. SQLite execution accuracy (EX)
determines the observed outcome.

After training, the runner freezes the checkpoint with the highest epoch-end
dev score and evaluates it once on all 500 test IDs. The two SQL result sets
are compared in the same read-only database with a shared 30-second deadline.
Each full run creates a model-, time- and mode-labelled directory under
`~/bird-original-runs/`. Use `delivery.json` to identify the frozen skill,
`summary.json` for test EX, `test/results.jsonl` for individual answers and
`phase_token_usage.json` for separate train/dev and test LLM usage and
embedding usage. Keep the manifest and effective config with the run.

## Fixed TriviaQA and HotpotQA

Use the same DeepSeek, SiliconFlow and worker environment as the fixed SearchQA
run. The QA entry selects the matching split fingerprints, initial skill and
output root from the benchmark name. Each benchmark has 1,600 train, 200 dev
and 1,000 test questions. Native training uses eight epochs of 40 steps (40
questions per step). The two adaptive settings first allow a stop at steps 240
and 160 respectively; the mild setting runs all 320 steps.

For example, choose `bench=triviaqa` or `bench=hotpotqa`:

```bash
bench=triviaqa
.venv/bin/python -Bu scripts/run_searchqa_fixed.py --benchmark "$bench" --check
.venv/bin/python -Bu scripts/run_searchqa_fixed.py --benchmark "$bench" --full
.venv/bin/python -Bu scripts/run_searchqa_fixed.py --benchmark "$bench" --full --early-stop mild
.venv/bin/python -Bu scripts/run_searchqa_fixed.py --benchmark "$bench" --full --early-stop rho075
.venv/bin/python -Bu scripts/run_searchqa_fixed.py --benchmark "$bench" --full --early-stop rho050
```

The check runs one train/dev step of the chosen benchmark. Full runs read the
CPU's fixed `SkillOpt/data/<benchmark>_split` files and write to fresh
model-, time- and mode-labelled directories in `~/<benchmark>-original-runs/`.
The target uses this checkout's QA prompts and EM/F1 scorer. A full run selects
a frozen skill from epoch-end validation and evaluates all 1,000 test IDs once.
`summary.json` reports test EM and F1; `phase_token_usage.json` reports train/dev
and test LLM usage separately.
