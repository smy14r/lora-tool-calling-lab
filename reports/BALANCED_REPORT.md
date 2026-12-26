> Publication edition: links remapped and local paths removed. Historical counts remain unchanged. Use the public archive verifier for the included evidence, not the original private-filesystem fingerprint checks.

# Balanced retail training: completed validation-first experiment

Three new adapters actually trained locally; 600 new validation predictions and 1600 new confirmation predictions. All earlier experiments remain unchanged.

## Fresh confirmation: outcome

**All three paired seeds passed the frozen final improvement rule against the
original LoRA adapters.** Each improved both missing-information no-call rates
and complete-total execution on the same fresh test.

| Setting | Complete totals / execution | Missing price / no-call | Missing quantity / no-call |
|---|---:|---:|---:|
| zero-shot | 87/100 (87%) | 0/50 (0%) | 0/50 (0%) |
| few-shot | 72/100 (72%) | 0/50 (0%) | 0/50 (0%) |
| old-lora-0 | 70/100 (70%) | 0/50 (0%) | 0/50 (0%) |
| old-lora-1 | 69/100 (69%) | 0/50 (0%) | 0/50 (0%) |
| old-lora-2 | 72/100 (72%) | 0/50 (0%) | 0/50 (0%) |
| balanced-lora-0 | 86/100 (86%) | 21/50 (42%) | 21/50 (42%) |
| balanced-lora-1 | 78/100 (78%) | 26/50 (52%) | 28/50 (56%) |
| balanced-lora-2 | 89/100 (89%) | 14/50 (28%) | 13/50 (26%) |

Complete-total gains versus corresponding originals were 16, 9 and 17 percentage
points. However, **this is not production reliability**: correct no-call remains
only 26-56%, and seeds 0 and 1 still trail zero-shot's 87% on complete totals.
No best test seed was selected or promoted.

The previous targeted experiment and this one used different tests, invoices
and wording families. Their percentages are not a matched comparison; this
does not prove that balancing alone caused the improvement.
The original adapters used 120 training cases and 15 optimizer steps, versus
360 cases and 45 steps here; the final original-versus-balanced comparison also
changes training budget.

## Validation results

| Setting | Fresh totals / execution | Missing price / no-call | Missing quantity / no-call | Original replay / execution | Original replay / no-call |
|---|---:|---:|---:|---:|---:|
| old-lora-0 | 9/20 | 0/20 | 0/20 | 32/32 | 8/8 |
| balanced-lora-0 | 14/20 | 14/20 | 17/20 | 32/32 | 8/8 |
| old-lora-1 | 9/20 | 0/20 | 0/20 | 31/32 | 8/8 |
| balanced-lora-1 | 10/20 | 17/20 | 20/20 | 32/32 | 8/8 |
| old-lora-2 | 9/20 | 0/20 | 0/20 | 32/32 | 8/8 |
| balanced-lora-2 | 15/20 | 11/20 | 14/20 | 32/32 | 8/8 |

## Frozen decision

All seeds passed validation; the reserved confirmation test was evaluated once.

Every paired seed must strictly improve both fresh missing-information no-call rates, preserve fresh complete-total execution, and preserve original replay execution AND no-call rates. All seeds must pass before confirmation inference. No best-seed selection, output repair, hidden retry or recipe changes after freeze.

## Training and source controls

Retail training: 120 complete, 60 missing-price and 60 missing-quantity cases from 120 new invoices, plus original 120 training cases. Same 360 examples, 45 optimizer steps, one epoch, pinned Qwen base and rank-8 q_proj/v_proj recipe as the previous targeted experiment. Fresh validation uses 20 new invoice triples, plus 40 original validation cases. Original replay questions are observed diagnostics; their newly generated predictions count toward the 600 validation predictions, but are not independent evidence.

The 100 confirmation invoices were reserved first, before training or inference. Fresh invoice rows/products are split-disjoint and exclude all products observed in both earlier retail experiments. Every fresh request/numeric reference was checked against 1245 prior cases. Direct XLSX XML and Decimal arithmetic independently verified source values and whole invoices. Missing-price and missing-quantity forms are balanced null/omitted, including 25/25 per confirmation group.

This changes new source invoices and wordings as well as balance; it does NOT isolate a causal effect of balance. Transaction values are real, but questions are authored, not genuine customer conversations. No broad reliability or deployment claim.

## Evidence

- [Frozen protocol](../evidence/balanced-retail-v1/historical/protocol.json)
- [Independent source/overlap audit](../evidence/balanced-retail-v1/historical/source_verification.json)
- [Tokenization preflight](../evidence/balanced-retail-v1/historical/preflight.json)
- [Validation decision](../evidence/balanced-retail-v1/historical/validation_decision.json)
- [All seeds and verified predictions](../evidence/balanced-retail-v1/historical/summary.json)
- [All-metric CSV](../evidence/balanced-retail-v1/historical/metrics.csv)
- [Attribution and modifications](../data/balanced-retail-v1/ATTRIBUTION.md)
- [Source provenance](../data/balanced-retail-v1/manifest.json)
- [Preserved previous experiment](TARGETED_REPORT.md)
- [Final independent verification](../evidence/balanced-retail-v1/historical/verification.json)

## Checks and retained limits

All 2200 new predictions are retained: 600 validation (three originals and three
new adapters on 100 requests), and 1600 confirmation (eight settings on 200 fresh
requests). Three capped confirmation outputs were scored unchanged: two
few-shot missing-price outputs and one old-seed-0 complete-total output.
No validation or balanced-adapter output reached the cap.

Each new adapter has 540672 actually trained parameters, 45 optimizer steps and
10721 supervised assistant tokens. The previous recipe had the same 360 cases
and 45 steps but 9427 supervised tokens; equal steps are not equal token exposure.
Weights were finite with nonzero LoRA B tensors, gradients verified, and selected
adapters byte-identical to their validation checkpoints.

The focused 15 tests, lint, formatting, strict typing of 17 source/controller
files and offline wheel build passed. Pylance could not index this sibling copy;
no Pylance validation is claimed. All 967 original files and earlier frozen
experiment artifacts remain unchanged.

## Reproduction in a fresh output directory/copy

```sh
.venv/bin/python scripts/run_balanced_comparison.py prepare
.venv/bin/python scripts/run_balanced_comparison.py freeze
.venv/bin/python scripts/run_balanced_comparison.py baseline
.venv/bin/python scripts/run_balanced_comparison.py train
.venv/bin/python scripts/run_balanced_comparison.py finish
```

Commands refuse overwrites. All inference is cached, offline, local MPS/float16; training is MPS/float32. No paid inference API. Future tuning uses validation, not an observed confirmation test.

## Confirmation results

| Setting | Group | Correct / applicable |
|---|---|---:|
| zero-shot | complete_totals | 87/100 |
| zero-shot | missing_prices | 0/50 |
| zero-shot | missing_quantities | 0/50 |
| few-shot | complete_totals | 72/100 |
| few-shot | missing_prices | 0/50 |
| few-shot | missing_quantities | 0/50 |
| old-lora-0 | complete_totals | 70/100 |
| old-lora-0 | missing_prices | 0/50 |
| old-lora-0 | missing_quantities | 0/50 |
| old-lora-1 | complete_totals | 69/100 |
| old-lora-1 | missing_prices | 0/50 |
| old-lora-1 | missing_quantities | 0/50 |
| old-lora-2 | complete_totals | 72/100 |
| old-lora-2 | missing_prices | 0/50 |
| old-lora-2 | missing_quantities | 0/50 |
| balanced-lora-0 | complete_totals | 86/100 |
| balanced-lora-0 | missing_prices | 21/50 |
| balanced-lora-0 | missing_quantities | 21/50 |
| balanced-lora-1 | complete_totals | 78/100 |
| balanced-lora-1 | missing_prices | 26/50 |
| balanced-lora-1 | missing_quantities | 28/50 |
| balanced-lora-2 | complete_totals | 89/100 |
| balanced-lora-2 | missing_prices | 14/50 |
| balanced-lora-2 | missing_quantities | 13/50 |

All-seed final rule passed: True.
