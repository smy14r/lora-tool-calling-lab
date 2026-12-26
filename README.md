# Evaluating LoRA Fine-Tuning for Tool Calling with Qwen

[![Checks](https://github.com/smy14r/lora-tool-calling-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/smy14r/lora-tool-calling-lab/actions/workflows/ci.yml)

A local research lab investigating whether small, low-rank weight updates can
make a language model select tools accurately **and avoid calling them when
required information is missing**.

**Conclusion:** LoRA changed behavior and the final recipe improved all three
seeds relative to their earlier adapters. It did **not** produce dependable
real-world tool calling. This is a controlled proof of concept, not a production
agent or a claim that fine-tuning always beats prompting.

## Research question

Can LoRA improve execution-grounded tool selection without sacrificing correct
calls or retained behavior? The distinction matters: well-formed JSON is not
necessarily the right call, and a plausible argument can invent missing data.

## What was built

- Pinned **Qwen2.5-0.5B-Instruct**, run locally with PyTorch, Transformers and PEFT.
- Four deterministic tools: length conversion, date arithmetic, purchase totals
  and catalog filtering; a record-lookup tool was held out in the synthetic study.
- Strict single-object JSON validation, tool/argument checks and actual execution.
  No prose extraction, output repair, retry-based selection or hidden filtering.
- Three training seeds, zero-shot/five-example baselines, grouped splits,
  frozen evaluation decisions, stochastic consistency and failure analysis.
- Synthetic cases followed by retail-backed diagnostics using real UCI prices
  and quantities, with **authored questions/labels**, not real customer dialogue.

LoRA trains **540,672 parameters** while keeping the base weights frozen.
Each new adapter started from the same Qwen base; adapters were not merged or
successively trained on top of previous adapters. This project uses PEFT
directly, not TRL.

## Final recorded results

Balanced retry, one fresh confirmation set at the time: 100 complete requests,
50 missing-price requests and 50 missing-quantity requests.
Complete columns count **correct execution**; missing-information columns count
**correct no-call responses**. Higher is better.

![Archived balanced-confirmation results for all eight settings, showing complete execution and missing-information no-call rates with their separate denominators.](reports/balanced_results.svg)

The chart uses percentages to compare differently sized groups; the table retains
the exact counts. Regenerate it from the verified archive without running a model:

```bash
python scripts/plot_balanced_results.py
```

| Setting | Complete /100 | Missing price /50 | Missing quantity /50 |
|---|---:|---:|---:|
| Zero-shot | 87 | 0 | 0 |
| Few-shot | 72 | 0 | 0 |
| Original LoRA seed 0 | 70 | 0 | 0 |
| Original LoRA seed 1 | 69 | 0 | 0 |
| Original LoRA seed 2 | 72 | 0 | 0 |
| Balanced LoRA seed 0 | 86 | 21 | 21 |
| Balanced LoRA seed 1 | 78 | 26 | 28 |
| Balanced LoRA seed 2 | 89 | 14 | 13 |

All three passed the predeclared paired improvement rule against their original
adapters. Complete execution improved by **16, 9 and 17 percentage points**.
However, correct no-call rates were only **26-56%**, and two seeds still trailed
zero-shot on complete totals. Three capped test outputs were retained and scored.

Training used 360 examples: **240 retail-backed authored cases** (120 complete,
60 missing-price, 60 missing-quantity) plus **120 synthetic replay cases** covering
the full tool set. Validation used 60 fresh retail cases plus 40 replay cases.
Every seed passed validation checks for improvement on both missing-information
groups and retention of complete execution, replay execution and replay no-call
before confirmation inference was permitted.

Recipe: rank 8, alpha 16, dropout 0.05, `q_proj`/`v_proj`, learning rate `1e-4`,
microbatch 1, accumulation 8, one epoch/45 optimizer steps, assistant-only
JSON/EOS supervision. Historical runs used Apple MPS, float32 training and
float16 inference; metadata records the exact versions and hashes.

### Earlier experiments, including failures

| Stage | Finding | Evidence |
|---|---|---|
| Synthetic study | Original adapters did not consistently beat unchanged Qwen/few-shot, particularly on missing information. | [Report](reports/SYNTHETIC_REPORT.md); summary only, not all original raw runs |
| Initial retail evaluation | Unchanged adapters did well on totals, poorly on missing prices. No training happened in this stage. | [Report](reports/UCI_REPORT.md); 1,000 raw predictions |
| Targeted retry | Missing-information training introduced complete-total regressions; the all-seed rule failed. | [Report](reports/TARGETED_REPORT.md); 1,900 raw predictions |
| Balanced retry | Validation-first retry improved every seed against its original adapter; reliability remained inadequate. | [Report](reports/BALANCED_REPORT.md); 2,200 raw predictions |

These are different test sets: compare settings **within** a stage, not raw
percentages across stages. The archive contains **5,100 actual model predictions**
from the three retail stages, including validation, with cases, raw outputs,
generation diagnostics and independently recomputable scores.

## Quick start: no model download

Python 3.10+; publication checks were run on Python 3.13. From the clone root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,real-data]"
verify-archive --root .
pytest -q
ruff check src tests scripts
ruff format --check src tests scripts
mypy
```

The archive verifier hashes the included data/adapters/evidence, reexecutes all
5,100 saved predictions, checks exact saved results/metrics, generation budgets,
prompt messages, adapter bindings and all 616 retail CSV cells.
It does **not** run Qwen, authenticate the original training event, or re-decode
token IDs without a base tokenizer. Original study verification checked token
decoding and trained tensors; those historical audits are retained separately.
Hashing detects changes relative to this archive, not external authenticity.
Without Torch, Torch-specific unit tests skip; CI installs the training extras.

For a tiny deterministic evaluator demonstration:

```bash
tool-calling evaluate --cases data/smoke_cases.jsonl \
  --predictions data/smoke_predictions.jsonl --output runs/fixture-demo
```

These smoke predictions are **fixtures**, not model-quality evidence.

## Run a model or train an adapter

```bash
python -m pip install -e ".[training,real-data]"
python scripts/download_model.py

# A training-split smoke run, not a new holdout result:
tool-calling infer --cases data/pilot/train.jsonl --limit 5 \
  --adapter adapters/balanced/seed-0 --output runs/model-smoke

# Train each seed independently from Qwen, using only train/validation:
for seed in 0 1 2; do
  tool-calling train-lora --data data/balanced-retail-v1 \
    --seed "$seed" --output "runs/balanced-seed-$seed"
done

# Replay the observed final benchmark with the published adapters:
python scripts/replay_balanced.py --output runs/balanced-replay
```

The replay script runs all eight settings once on all three groups, using fixed
five-example prompts, greedy decoding, seed 0, a 256-token output budget and
8192-token context budget. It saves new raw outputs/scores without changing the
archive. `--device cpu`, `mps` or `cuda` can override automatic selection.
Use a new output directory each time. **Replaying this already-observed benchmark
is not new independent confirmation**, and different hardware/dependency
versions can change predictions. See [reproduction notes](REPRODUCIBILITY.md)
for dependency versions, optional source downloads and publication changes.

The base download is roughly 1 GB and runs locally without paid inference APIs.
Base weights/cache, new runs and raw retail downloads are ignored by Git.
Adapters are small updates, not standalone language models; see their
[model card](adapters/README.md).

## Research decisions & lessons learned

- **Score execution, not just formatting.** Valid JSON can still select the wrong
  tool, invent missing arguments or produce an incorrect result.
- **Protect tradeoffs across seeds.** The targeted retry showed that better no-call
  behavior can come at the expense of complete requests. Validation-first,
  all-seed checks made the balanced retry more informative than choosing one winner.
- **Test retention rather than assume it.** Synthetic replay retained broader tool
  coverage, but preserved execution and no-call behavior still needed explicit checks.
- **Keep negative evidence.** Failed recipes, capped outputs and seed variation
  belong in the report; a passed improvement rule is not production reliability.

## Limits and lessons

- Small model, one retail domain, authored templates, limited seeds and finite
  holdouts: no broad customer-language/generalization claim.
- No matched-budget real-only ablation was run; the mixed recipe's improvement
  does not prove mixing beats real-only or identify the causal contribution of
  transaction data versus supervision, balance or extra training.
- Prior tests informed later diagnosis; later sets were newly reserved at the
  time, but all published tests are now observed. Replay is diagnostic data.
- Passing a paired rule does not prove production reliability or a statistically
  universal improvement.
- Structured required-field checks and deterministic calculation are sensible
  deployment safeguards, but **were not implemented** in this research phase.

## Repository map and license

- [Source](src/reliable_tool_calling_lora/): tools, evaluator, data builders,
  inference, training, consistency/uncertainty and archive verification.
- [Tests](tests/), [data](data/), [adapters](adapters/) and
  [evidence index](evidence/index.json).
- [Reports](reports/) preserve both improvements and negative results.
- [MIT](LICENSE) for project code/docs; Qwen/Glaive Apache-2.0 and UCI CC BY 4.0
  remain separate. Read [third-party notices](THIRD_PARTY_NOTICES.md) before reuse.
