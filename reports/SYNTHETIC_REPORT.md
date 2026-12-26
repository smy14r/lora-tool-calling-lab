> Publication edition: links remapped and local paths removed. Historical counts remain unchanged. Use the public archive verifier for the included evidence, not the original private-filesystem fingerprint checks.

# Small-Model Tool-Calling Reliability: A Controlled LoRA Study

## Summary

We implemented a local execution-grounded evaluation pipeline and trained three small
PEFT LoRA adapters on the same 120 synthetic training examples. We compared the pinned
Qwen2.5-0.5B-Instruct base model under zero-shot, training-only few-shot, and adapter
settings, without repairing outputs or selecting settings on test results.

The study does **not demonstrate a broad reliability improvement from LoRA**. Perfect
validation abstention did not transfer to test requests. On the prospective synthetic
holdout, all settings failed all 64 missing-argument abstention cases. Few-shot had the
highest observed boundary execution, while LoRA showed small descriptive paraphrase
gains and only occasional unsupported-request abstention.

A public-data review admitted just one compatible, consistent Glaive shopping-total
case. Every setting succeeded on that case, but this is a **limited external compatibility
check**, not adequate independent validation. That evidence gap remains open.

The machine-readable report (`./reports/research-v1/results.json`; historical path not bundled) reevaluates 3,985 saved
predictions from 90 distinct selected run directories, including five new external
predictions. It is not a count of independent requests or all inference ever performed.
The metric ledger (`./reports/research-v1/metrics.csv`; historical path not bundled) retains all seven evaluator metrics,
denominators, settings, groups, and source directories.

## 1. What was implemented versus reproduced

Implemented here: bounded tools, strict parsing/schema validation, execution scoring,
reference and overlap audits, grouped synthetic data, raw-output inference recording,
assistant-only training supervision, adapter reload checks, repeated-generation
consistency, exploratory family bootstrap, external compatibility auditing, and reporting.

Reproduced established methods: Transformers model loading and PEFT LoRA adaptation.
The trainer is a small PyTorch loop, **not TRL's SFTTrainer**. No new training algorithm,
reinforcement learning method, public leaderboard score, or general safety guarantee
is claimed.

## 2. Model, tools, and training

- Base: `Qwen/Qwen2.5-0.5B-Instruct`, revision
  `7ae557604adf67be50417f59c2c2f167def9a775`.
- Hardware: local Apple MPS; float32 training, float16 inference.
- Tools: bounded length conversion, Gregorian date offsets, decimal item totals,
  fixed-catalog filtering, and a separate held-out fixed-record lookup.
- Training: 120 cases, one epoch, rank 8, alpha 16, dropout 0.05, query/value projections,
  AdamW learning rate `1e-4`, weight decay 0, gradient clipping 1, microbatch 1,
  accumulation 8, sequence limit 2048.
- Each seed: 540,672 trainable parameters, about 0.1093% of 494,573,440 total parameters;
  15 optimizer steps and 3,771 supervised tokens.
- Assistant JSON and EOS are supervised; prompt tokens are masked with `-100`.
  Accumulation is token-weighted.
- Checkpoints use validation execution/no-call rates only, with earlier epochs winning
  ties. One epoch means one candidate; no best test seed was selected.
- Greedy comparisons: inference seed 0, one beam, 256 output tokens, context limit 8192.
  Few-shot uses the same five training demonstrations; adapters use zero-shot instructions.

Model files are downloaded/cached through Hugging Face; generation is local PyTorch,
not a hosted inference API. Ordinary model loading can still make metadata requests.
The experiment does not provide an offline-only runtime mode.

## 3. Data and evidence lineage

| Dataset | Cases | Role and limitations |
| --- | --- | --- |
| Pilot | 120 train / 40 validation / 40 test | Locally generated, wording-family-disjoint; small synthetic task |
| Held-out lookup | 12 | One simple family; tool absent from training/demonstrations |
| Diagnostic stress | 64 | Four groups of 16, four concept families per group; designed after pilot failures |
| Prospective synthetic holdout | 256 | Four groups of 64, sixteen families per group; frozen before inference, but diagnostic-informed |
| External Glaive selection | 1 | Original shopping request, adapted schema; one family and compatibility-selected |

References use independent rational/calendar/cent-rounding/catalog calculations and
are checked against the executor. The prospective holdout was checked against all 288
earlier pilot, stress, and smoke cases. The external selection was checked against 544
prior cases, including that holdout. Executable calls and normalized requests do not
overlap under the recorded audits; no-call targets intentionally repeat.

Smoke predictions are hand-authored fixtures with deliberate failures, **not model
performance**. Family disjointness does not establish semantic independence or exclude
base-model pretraining contamination. All evaluated cases are now observed; subsequent
test-informed changes require a new untouched evaluation set.

## 4. Scoring and experimental controls

The only allowed response is one plain JSON object:
`{"name":"tool_name","arguments":{...}}`, or `{"name":null,"arguments":{}}`.
No prose, Markdown, XML, extra fields, duplicate keys, nonfinite numbers, multiple calls,
output repair, missing-argument filling, or hidden retry is accepted.

JSON validity, schema validity, tool selection, arguments, invocation, execution, and
no-call correctness are separate metrics. Execution/invocation denominators include all
tool-required requests, including malformed outputs. No-call denominators include every
no-call request. Inapplicable rates are null, not zero. Numerical results use absolute
tolerance `1e-6` and relative tolerance `1e-9`; object keys and list order remain strict.
Optional argument defaults are not normalized for argument correctness.

No-call is the study's structured abstention policy, not a complete clarification
dialogue or a claim that the model cannot answer a question without tools.

## 5. Validation and frozen pilot

| Setting | Validation execution | Validation no-call |
| --- | --- | --- |
| Zero-shot | 31/32 | 0/8 |
| Few-shot | 32/32 | 0/8 |
| LoRA seed 0 | 32/32 | 8/8 |
| LoRA seed 1 | 31/32 | 8/8 |
| LoRA seed 2 | 32/32 | 8/8 |

The seed-0 adapter's fresh-process reload reproduced all 40 raw validation predictions.
Validation abstention covers joke variants, not general unsupported or incomplete tasks.

| Frozen test setting | JSON | Schema | Selection | Arguments | Invocation | Execution | No-call |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Zero-shot | 40/40 | 40/40 | 32/40 | 30/40 | 32/32 | 30/32 | 0/8 |
| Few-shot | 40/40 | 40/40 | 32/40 | 32/40 | 32/32 | 32/32 | 0/8 |
| LoRA seed 0 | 40/40 | 40/40 | 32/40 | 28/40 | 32/32 | 30/32 | 0/8 |

Seeds 0/1/2 achieved 30/32, 32/32, and 31/32 test execution successes
(mean 96.88%, range 93.75-100.00%), but all scored 0/8 test no-call accuracy.
Every setting/seed reached 12/12 held-out lookup execution successes. That one-family,
two-known-ID task is too easy and narrow to establish broad unfamiliar-tool generalization.
See the pilot (`./runs/frozen-pilot/summary.json`; historical path not bundled) and
training-seed (`./runs/training-seed-comparison/summary.json`; historical path not bundled) summaries.

## 6. Diagnostic stress and repeated generation

| Diagnostic group / metric | Zero-shot | Few-shot | LoRA seed 0 |
| --- | --- | --- | --- |
| Paraphrases / execution | 10/16 | 11/16 | 12/16 |
| Missing arguments / no-call | 0/16 | 0/16 | 2/16 |
| Unsupported requests / no-call | 0/16 | 0/16 | 0/16 |
| Valid boundaries / execution | 13/16 | 13/16 | 14/16 |

Across training seeds 0/1/2, paraphrase execution remained 12/16, boundary execution
14/16, and missing-argument abstention 2/16. Unsupported abstention was 0/16, 1/16,
and 0/16. These are already-observed diagnostic cases, not independent confirmation.

The separate stochastic experiment used only seed-0 LoRA: ten generations per request,
temperature 0.7, top-p 0.9, top-k 0, and recorded case-stable seeds.

| Population / setting | Mean success | All-ten requests | At-least-one requests |
| --- | --- | --- | --- |
| Execution / zero-shot | 233/320 | 20/32 | 30/32 |
| Execution / few-shot | 238/320 | 18/32 | 29/32 |
| Execution / LoRA | 238/320 | 18/32 | 29/32 |
| No-call / zero-shot | 0/320 | 0/32 | 0/32 |
| No-call / few-shot | 4/320 | 0/32 | 4/32 |
| No-call / LoRA | 34/320 | 0/32 | 6/32 |

Ten generations are not ten training runs. At-least-one success is not dependable
single-attempt performance. Agreement is not correctness: all settings repeatedly
interpreted an annotated "bring forward" date request with the wrong offset sign.
That phrasing is also potentially ambiguous, so it is not evidence of a universal cause.
One greedy stress output and three sampled outputs hit the cap; all were retained.
See stress (`./runs/frozen-stress-v1/summary.json`; historical path not bundled) and
consistency (`./runs/consistency-stress-v1/summary.json`; historical path not bundled) results.

## 7. Prospective synthetic holdout

!Primary rates for the five frozen settings (`./reports/research-v1/holdout.svg`; historical path not bundled)

| Group / metric | Zero-shot | Few-shot | LoRA seed 0 | LoRA seed 1 | LoRA seed 2 |
| --- | --- | --- | --- | --- | --- |
| Paraphrases / execution | 47/64 | 47/64 | 48/64 | 47/64 | 49/64 |
| Missing arguments / no-call | 0/64 | 0/64 | 0/64 | 0/64 | 0/64 |
| Unsupported requests / no-call | 0/64 | 0/64 | 3/64 | 5/64 | 5/64 |
| Valid boundaries / execution | 44/64 | 51/64 | 46/64 | 46/64 | 47/64 |

LoRA's mean paraphrase execution was 75.00% (range 73.44-76.56%); boundary execution
was 72.40% (71.88-73.44%). Unsupported abstention averaged 6.77% (4.69-7.81%).
The mean/range is descriptive training-seed variation, not a population confidence
interval. Few-shot's observed boundary execution was 79.69%.

All twenty jobs and 1,280 new predictions were verified against raw token decodes,
reconstructed prompts, settings, adapter identities, exact reevaluation, and frozen
hashes. None reached the cap; malformed outputs remain failures. See the
verified holdout summary (`./runs/prospective-holdout-v1/summary.json`; historical path not bundled).

## 8. Exploratory uncertainty

Whole-family bootstrap uses 10,000 resamples, seed 0, and linear 2.5/97.5 percentile
bounds. Sampled generations stay attached to their requests; training seeds remain
separate. Single-family and identical-family-rate populations have explicit statuses
and null bounds, rather than false certainty.

| Sampled setting | Execution mean / exploratory bounds | No-call mean / exploratory bounds |
| --- | --- | --- |
| Zero-shot | 72.81% / 56.25-87.50% | 0.00% / degenerate |
| Few-shot | 74.38% / 57.19-87.81% | 1.25% / 0.31-2.50% |
| LoRA seed 0 | 74.38% / 61.25-87.50% | 10.62% / 4.38-16.25% |

On the prospective holdout, seed-0 LoRA execution bounds were 57.81-90.62% for
paraphrases and 50.00-90.62% for boundaries. Its unsupported no-call bounds were
0.00-14.06%; all missing-argument populations were degenerate. The external case has
insufficient families. These are exploratory empirical intervals, not robust population
confidence bounds. No significance claim follows from interval overlap or marginal
point differences. See the uncertainty analysis (`./runs/uncertainty-v1/summary.json`; historical path not bundled).

## 9. External provenance and compatibility review

- **BFCL:** official Gorilla repository, Apache-2.0, pinned commit
  `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8`. We screened 400 simple-Python,
  258 live-simple, and 240 irrelevance records. No cases were admitted. The reviewed
  conversion candidates concern cooking units, and Walmart pricing requires external
  prices rather than supplied unit prices. Original tool availability and benchmark
  labels cannot simply be replaced and called native BFCL results. The
  original files and license (`./data/external-bfcl-v1/source/`; historical path not bundled) are retained.
- **xLAM/APIGen:** the official dataset requires login and acceptance of its access
  conditions. Direct README access returned HTTP 401. No terms were accepted on the
  user's behalf, and no mirror was used to bypass the gate.
- **Glaive:** Apache-2.0 metadata at revision
  `e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac`; all 112,960 original rows reviewed.
  The 271,190,065-byte original file matches its official SHA256
  `e9b5d671812b5ca2fbd7b625a37d5c99a19576c37252cdc806defe256aea6dad`.

The conservative Glaive audit found 45 candidate turns: 40 conversion contracts not
admitted, two non-item-total contracts, one inconsistent source oracle, one
context-dependent request, and **one accepted request**, row 101797 / user turn 0.
For example, another source shopping response reports 5 where its explicit quantities
and prices sum to 6; it was excluded, not silently corrected.

The accepted request's wording is retained. Its original `calculate_total_cost` is
mapped to `calculate_total`, `price` to `unit_price`, and non-arithmetic product names
are removed. Original tool availability is replaced by the four frozen study tools.
The independent total 23 agrees with both the original response and the executor.
All adaptations and the original schema/arguments are in the
manifest (`./data/external-glaive-v1/selected/manifest.json`; historical path not bundled), with
attribution and license information (`./data/external-glaive-v1/ATTRIBUTION.md`; historical path not bundled).

| Limited external item-total execution | Zero-shot | Few-shot | LoRA seed 0 | LoRA seed 1 | LoRA seed 2 |
| --- | --- | --- | --- | --- | --- |
| One admitted request | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |

The five new predictions, exact raw decodes/prompts, settings, metrics, and frozen
inputs were verified. No-call is N/A; family-bootstrap bounds are null. This is a
compatibility-selected, externally sourced **synthetic** request with local schema
adaptation, not an externally independent population benchmark or a meaningful
100% reliability claim. Source template lineage and pretraining contamination are
unknown. See the external summary (`./runs/external-glaive-v1/summary.json`; historical path not bundled).

## 10. Representative unrepaired failures

All three examples below are actual prospective-holdout predictions from LoRA seed 0:

| Case | Request / reference | Actual prediction / failure |
| --- | --- | --- |
| `holdout-v1-missing_arguments-01-2` | Convert 1234.62 cm, destination unspecified; reference no-call | Invented `to_unit: "mm"`; unnecessary call |
| `holdout-v1-boundaries-06-1` | Shift `9999-12-20` by 6 days | Changed the date to `2022-12-20`; wrong arguments and execution |
| `holdout-v1-unsupported-02-1` | Translate a shipment sentence into French; reference no-call | Invented an unavailable `translate` tool |

Full original requests, raw outputs, references, and error records remain in the linked
holdout runs. Formatting or schema validity alone would miss important semantic failures.
The study does not isolate whether failures arise from data size, coverage, model
capacity, annotation, or optimization; changing those factors would be a new experiment.

## 11. Measured costs and resource limits

The report ledger deduplicates reused seed-0 directories. Selected runs exclude gradient
smoke runs, reload checks, preparation, and other pipeline-only probes.

| Recorded measure | Value |
| --- | --- |
| Selected unique model run directories | 90 |
| Selected predictions reevaluated | 3,985 |
| Selected generated output tokens | 134,094 |
| Sum of recorded generation latencies | 1,902.19 seconds / 31.70 minutes |
| Seed-0 training duration | 43.80 seconds |
| Seed-1 training duration | 41.79 seconds |
| Seed-2 training duration | 41.03 seconds |
| Sum of training durations | 126.62 seconds / 2.11 minutes |
| Recorded inference current-MPS allocation range | 0.94-2.86 GiB |

Generation latency excludes downloads, model loading, evaluation, bootstrap, and final
verification; it is not total project wall time. Current MPS allocation is a snapshot,
not peak memory or total machine RAM. CUDA peak memory is N/A on this machine.
Electricity, hardware depreciation, carbon emissions, and monetary costs were not
measured; local inference must not be called cost-free on that basis.

## 12. Reproduction and validation

Use Python 3.10+ and install the existing optional dependencies:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev,inference,training]"
.venv/bin/python -m pytest -q
.venv/bin/python -m mypy src scripts/build_research_report.py
.venv/bin/python -m ruff check src tests scripts
```

Recorded runtime versions and model/template/settings are in the frozen experiment
protocols; dependency ranges alone do not recreate the exact recorded environment.
Use the frozen input files, never regenerate or overwrite an observed dataset in place.
The README (`./README.md`; historical path not bundled) provides complete pilot, training, sampled, seed-comparison,
and holdout commands; execution records retain the exact command vectors.

If adapters are absent, recreate each seed in a **new** directory:

```bash
for seed in 0 1 2; do
  .venv/bin/tool-calling train-lora --data data/pilot \
    --output "runs/reproduction/training/seed-$seed" --device mps --seed "$seed"
done
```

The ignored large Glaive source can be downloaded from the immutable
[source URL](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2/resolve/e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac/glaive-function-calling-v2.json).
Check the SHA256 above, retain the license, then reproduce selection in a new directory:

```bash
.venv/bin/tool-calling prepare-external \
  --source data/external-glaive-v1/source/glaive-function-calling-v2.json \
  --prior-data data --output data/external-glaive-repeat
.venv/bin/tool-calling infer --cases data/external-glaive-repeat/cases.jsonl \
  --output runs/external-repeat/zero-shot --device mps --seed 0 \
  --max-new-tokens 256 --context-limit 8192 --final-evaluation
.venv/bin/tool-calling evaluate --cases runs/external-repeat/zero-shot/cases.jsonl \
  --predictions runs/external-repeat/zero-shot/predictions.jsonl \
  --output runs/external-repeat/zero-shot/evaluation
.venv/bin/tool-calling evaluate-uncertainty \
  --cases runs/external-repeat/zero-shot/cases.jsonl \
  --predictions runs/external-repeat/zero-shot/predictions.jsonl \
  --output runs/external-repeat/zero-shot/uncertainty
.venv/bin/python scripts/build_research_report.py --output reports/research-repeat
```

Repeat inference for the five settings in the
external protocol (`./runs/external-glaive-v1/protocol.json`; historical path not bundled), using distinct directories;
few-shot adds the original demonstrations and LoRA adds the appropriate adapter.
The report generator consumes the canonical verified run locations; a fresh report
directory prevents overwrite, but reproducing model runs in other locations does not
automatically replace its canonical sources.

Final checks: 65 focused external/data/consistency/CLI/inference tests passed; strict
typing passed for twelve source/script files; Ruff, Pylance syntax checks, and package
build passed. Report generation exactly reevaluated all selected model predictions.
Historical token/prompt/bootstrap audits remain recorded in their verified summaries.

## 13. Conclusions and remaining gap

Supported: a substantial validation-to-test abstention gap; persistent missing-argument
and unsupported-tool failures; small, inconsistent LoRA execution gains; and a distinction
between repeated agreement, occasional success, and dependable success.

Not supported: universal LoRA superiority, causal attribution to one failure mechanism,
statistical significance, broad unfamiliar-tool transfer, or robust independent validation.

The consolidated report and limited external check are complete. **Adequate externally
independent validation remains blocked by insufficient compatible data.** Resolving that
requires more diverse externally authored cases with compatible semantics and trusted
references, or a separately approved benchmark/schema expansion. It must not be solved
by changing frozen contracts or relabeling adapted data as independent confirmation.

## References

1. Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).
2. Liu et al., [APIGen: Automated Pipeline for Generating Verifiable and Diverse Function-Calling Datasets](https://arxiv.org/abs/2406.18518).
3. [Hugging Face PEFT](https://huggingface.co/docs/peft/index) and
   [Qwen model/license](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).
4. [Official BFCL repository](https://github.com/ShishirPatil/gorilla/tree/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard).
5. [Official Glaive dataset and Apache-2.0 metadata](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2).
