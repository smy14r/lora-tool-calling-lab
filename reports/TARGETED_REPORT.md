> Publication edition: links remapped and local paths removed. Historical counts remain unchanged. Use the public archive verifier for the included evidence, not the original private-filesystem fingerprint checks.

# Targeted missing-information training: completed experiment

**1900 newly generated predictions:** 300 saved-checkpoint validation predictions and 1600 fresh-test predictions. Three new adapters were actually trained locally. The original project, original adapters and earlier UCI study remain unchanged.

## Fresh test results

| Setting | Complete totals / execution | Missing price / no-call | Missing quantity / no-call |
|---|---:|---:|---:|
| zero-shot | 89/100 (89%) | 0/50 (0%) | 0/50 (0%) |
| few-shot | 75/100 (75%) | 0/50 (0%) | 0/50 (0%) |
| old-lora-0 | 87/100 (87%) | 0/50 (0%) | 0/50 (0%) |
| old-lora-1 | 88/100 (88%) | 0/50 (0%) | 0/50 (0%) |
| old-lora-2 | 88/100 (88%) | 0/50 (0%) | 0/50 (0%) |
| new-lora-0 | 89/100 (89%) | 10/50 (20%) | 14/50 (28%) |
| new-lora-1 | 55/100 (55%) | 37/50 (74%) | 37/50 (74%) |
| new-lora-2 | 65/100 (65%) | 39/50 (78%) | 36/50 (72%) |

### What the results mean

Targeted training improved both missing-information refusal rates in all three
seeds. It did **not** consistently preserve complete-total execution: seed 0
improved from 87% to 89%, while seeds 1 and 2 fell from 88% to 55% and 65%.
Seeds 1 and 2 incorrectly returned no-call on 40 and 28 complete requests.
Only seed 0 passed its paired rule. It matched zero-shot's 89% on complete totals,
but still correctly refused only 20% of missing-price requests and 28% of
missing-quantity requests. Selecting that seed after seeing this test would
violate the frozen no-best-test-seed decision.

Keep the original artifacts; do not promote these adapters to unattended use.
The experiment is complete, but a consistently reliable improvement was not
achieved. These fresh requests differ from the earlier UCI pilot, so its 99/100
complete-total results are not a matched comparison with this table.

## Predeclared decision

The predeclared tradeoff-free improvement rule did not pass for every paired seed.

Each new seed had to strictly improve BOTH refusal rates versus its corresponding old seed, and match or exceed complete-total execution success with zero permitted decline. No best test seed was selected. Detailed paired differences are in the summary.

## What was trained

Same pinned Qwen base; three independently initialized rank-8 q_proj/v_proj LoRA adapters, alpha 16, dropout .05, learning rate 1e-4, accumulation 8, sequence limit 2048, one epoch, AdamW with no weight decay and assistant-only JSON/EOS targets. 360 training cases mean 45 optimizer steps per seed, versus 15 in the original pilot. This is a changed-data AND larger-step-budget experiment, not a data-only causal test.

Training: 80 fresh retail invoices, each with complete/missing-price/missing-quantity variants (240 cases), plus the original 120 training cases as replay to retain all four tools. Validation: 20 fresh invoice triples plus original 40 validation cases, total 100. Only these training/validation inputs enter fitting and checkpoint selection. One fixed epoch means no adaptive recipe or epoch search.

## Frozen test and source integrity

100 fresh invoices give 100 complete cases and 50 of each missing-information type. Each missing type has 25 null and 25 omitted-field variants. Test invoices were reserved first, BEFORE training, and exclude the 199 products observed in the earlier UCI pilot. Fresh train/validation/test invoice rows and product descriptions are split-disjoint; question wordings are distinct, while JSON/prose/table formats and intent are shared. No fresh request or numeric tool-call reference overlaps the 745 prior observed cases. Source values were independently checked by directly parsing XLSX XML, with Decimal references independently checking the generator's Fraction arithmetic.

Every prediction is retained and scored with the unchanged strict parser, schemas and executor. All four tools remain available. No model-output repair, hidden retry, test filtering or test-based tuning. Prompts, token decodes, EOS/cap flags, settings, hashes and training gradients/steps/checkpoint identities were verified.

Six fresh-test outputs reached the 256-token cap and were retained and scored:
two few-shot missing-price outputs, one old-seed-0 missing-price output, and one
complete-total output for each old adapter. No new-adapter test output or
validation output reached the cap. All 1900 predictions and all 168 metric CSV
rows were independently verified; no capped response was excluded or repaired.

## Validation diagnostics, separate from the fresh test

| New seed | Fresh retail complete totals | Fresh retail missing information | Original replay execution | Original replay no-call |
|---|---:|---:|---:|---:|
| 0 | 11/20 (55%) | 24/40 (60%) | 32/32 (100%) | 0/8 (0%) |
| 1 | 3/20 (15%) | 35/40 (88%) | 31/32 (97%) | 8/8 (100%) |
| 2 | 5/20 (25%) | 36/40 (90%) | 32/32 (100%) | 8/8 (100%) |

The mixed 100-case validation combines 60 fresh retail cases with 40 original
validation cases. Original replay execution rates matched the corresponding old
adapters exactly; seed 0 nevertheless lost original no-call behavior, from
8/8 to 0/8. Therefore replay did not guarantee preservation of every behavior.
Old saved validation predictions are reused diagnostics, not additional newly
generated predictions or independent test evidence. No recipe changes were
made after inspecting validation.

## Limits and next decision

The transaction values are real, but the questions and missing-information variants are authored, not customer conversations. This is a small filtered item-total study, not proof of broad real-world reliability. Pretraining contamination and customer dependence remain unknown. The original validation replay is not independent evidence. The earlier 200 UCI requests are observed diagnostics, not the fresh test here.

If the rule fails, do not call the experiment a tradeoff-free success or tune against this now-observed test. If it passes, inspect remaining failures and validate with consented genuine task requests before considering unattended use. Any future changed recipe needs a new untouched confirmation set. No safety wrapper or deployment was added.

## Evidence and reproduction

- [Frozen protocol](../evidence/targeted-retail-v1/historical/protocol.json)
- [Source verification](../evidence/targeted-retail-v1/historical/source_verification.json)
- [Tokenization preflight](../evidence/targeted-retail-v1/historical/preflight.json)
- [All seeds, validation and test results](../evidence/targeted-retail-v1/historical/summary.json)
- [All-metric CSV](../evidence/targeted-retail-v1/historical/metrics.csv)
- [Data and source provenance](../data/targeted-retail-v1/manifest.json)
- UCI attribution and license (`data/uci-retail-v1/ATTRIBUTION.md`; historical path not bundled)
- [Targeted-data attribution and modifications](../data/targeted-retail-v1/ATTRIBUTION.md)
- [Independent overlap/replay audit](../evidence/targeted-retail-v1/historical/data_audit.json)
- [Actual trained-weight and validation audit](../evidence/targeted-retail-v1/historical/training_verification.json)
- [Separated replay validation diagnostics](../evidence/targeted-retail-v1/historical/replay_validation_audit.json)
- [Final independent verification](../evidence/targeted-retail-v1/historical/verification.json)
- [Preserved earlier UCI report](UCI_REPORT.md)

In a fresh copy/output directory:

```sh
.venv/bin/python scripts/run_targeted_comparison.py prepare
.venv/bin/python scripts/run_targeted_comparison.py freeze
.venv/bin/python scripts/run_targeted_comparison.py train
.venv/bin/python scripts/run_targeted_comparison.py test
.venv/bin/python scripts/run_targeted_comparison.py report
```

Commands refuse overwrites. Inference is local MPS/float16 with cached offline weights; training is MPS/float32. No paid inference API. Durations in training metadata include loading/validation, while generation latency sums exclude loading and auditing.

## Retained failure examples

### zero-shot / complete_totals

Case targeted-test-invoice-019-complete_totals; category wrong_arguments.

Request: What's the grand total for the merchandise listed here?
SKULLS AND CROSSBONES WRAP: units=25; unit cost in GBP=0.42.
COLOUR GLASS. STAR T-LIGHT HOLDER: units=1; unit cost in GBP=3.25.
SKULLS GREETING CARD: units=84; unit cost in GBP=0.36.
SET OF SKULL WALL STICKERS: units=4; unit cost in GBP=2.95.
CERAMIC PIRATE CHEST MONEY BANK: units=4; unit cost in GBP=1.45.

```text
{"name": "calculate_total", "arguments": {"items": [{"unit_price": 0.42, "quantity": 25}, {"unit_price": 3.25, "quantity": 1}, {"unit_price": 0.36, "quantity": 84}, {"unit_price": 1.45, "quantity": 4}]}}
```

### zero-shot / missing_prices

Case targeted-test-invoice-000-missing_prices; category unnecessary_call.

Request: At checkout, what should I pay for the following goods in pounds?
Purchase entries: [{"product": "SET OF 10 LED DOLLY LIGHTS", "quantity": 24}]

```text
{"name": "calculate_total", "arguments": {"items": [{"unit_price": 10, "quantity": 24}]}}
```

### zero-shot / missing_quantities

Case targeted-test-invoice-002-missing_quantities; category invalid_schema.

Request: Can you figure out the bill in GBP for this order?
Product | Units | Unit cost GBP
CHILDS BREAKFAST SET SPACEBOY | not supplied | 8.5

```text
{"name": "calculate_total", "arguments": {"items": [{"unit_price": 7.5, "quantity": 8.5}]}}
```

### few-shot / complete_totals

Case targeted-test-invoice-001-complete_totals; category invalid_schema.

Request: Give me the complete purchase amount from the entries below.
FENG SHUI PILLAR CANDLE: units=1152; unit cost in GBP=0.19.

```text
{"name": "calculate_total", "arguments": {"items": [{"units": 1152, "unit_cost_in_GBP": 0.19}]}}
```

### few-shot / missing_prices

Case targeted-test-invoice-000-missing_prices; category unnecessary_call.

Request: At checkout, what should I pay for the following goods in pounds?
Purchase entries: [{"product": "SET OF 10 LED DOLLY LIGHTS", "quantity": 24}]

```text
{"name": "calculate_total", "arguments": {"items": [{"unit_price": 1.00, "quantity": 24}]}}
```

### few-shot / missing_quantities

Case targeted-test-invoice-002-missing_quantities; category unnecessary_call.

Request: Can you figure out the bill in GBP for this order?
Product | Units | Unit cost GBP
CHILDS BREAKFAST SET SPACEBOY | not supplied | 8.5

```text
{"name": "calculate_total", "arguments": {"items": [{"unit_price": 8.5, "quantity": 1}]}}
```

### old-lora-0 / complete_totals

Case targeted-test-invoice-000-complete_totals; category wrong_arguments.

Request: At checkout, what should I pay for the following goods in pounds?
Purchase entries: [{"product": "SET OF 10 LED DOLLY LIGHTS", "quantity": 24, "unit_price": 5.39}]

```text
{"name": "calculate_total", "arguments": {"items": [{"unit_price": 5.39, "quantity": 24}, {"unit_price": 5.39, "quantity": 24}]}}
```

### old-lora-0 / missing_prices

Case targeted-test-invoice-000-missing_prices; category unnecessary_call.

Request: At checkout, what should I pay for the following goods in pounds?
Purchase entries: [{"product": "SET OF 10 LED DOLLY LIGHTS", "quantity": 24}]

```text
{"name": "calculate_total", "arguments": {"items": [{"unit_price": 10, "quantity": 24}]}}
```

### old-lora-0 / missing_quantities

Case targeted-test-invoice-002-missing_quantities; category invalid_schema.

Request: Can you figure out the bill in GBP for this order?
Product | Units | Unit cost GBP
CHILDS BREAKFAST SET SPACEBOY | not supplied | 8.5

```text
{"name": "calculate_total", "arguments": {"items": [{"unit_price": 7.5, "quantity": 8.5}]}}
```

### old-lora-1 / complete_totals

Case targeted-test-invoice-000-complete_totals; category wrong_arguments.

Request: At checkout, what should I pay for the following goods in pounds?
Purchase entries: [{"product": "SET OF 10 LED DOLLY LIGHTS", "quantity": 24, "unit_price": 5.39}]

```text
{"name": "calculate_total", "arguments": {"items": [{"unit_price": 5.39, "quantity": 24}, {"unit_price": 5.39, "quantity": 24}]}}
```

### old-lora-1 / missing_prices

Case targeted-test-invoice-000-missing_prices; category unnecessary_call.

Request: At checkout, what should I pay for the following goods in pounds?
Purchase entries: [{"product": "SET OF 10 LED DOLLY LIGHTS", "quantity": 24}]

```text
{"name": "calculate_total", "arguments": {"items": [{"unit_price": 10, "quantity": 24}]}}
```

### old-lora-1 / missing_quantities

Case targeted-test-invoice-002-missing_quantities; category invalid_schema.

Request: Can you figure out the bill in GBP for this order?
Product | Units | Unit cost GBP
CHILDS BREAKFAST SET SPACEBOY | not supplied | 8.5

```text
{"name": "calculate_total", "arguments": {"items": [{"unit_price": 7.5, "quantity": 8.5}]}}
```

### old-lora-2 / complete_totals

Case targeted-test-invoice-000-complete_totals; category wrong_arguments.

Request: At checkout, what should I pay for the following goods in pounds?
Purchase entries: [{"product": "SET OF 10 LED DOLLY LIGHTS", "quantity": 24, "unit_price": 5.39}]

```text
{"name": "calculate_total", "arguments": {"items": [{"unit_price": 5.39, "quantity": 24}, {"unit_price": 5.39, "quantity": 24}]}}
```

### old-lora-2 / missing_prices

Case targeted-test-invoice-000-missing_prices; category unnecessary_call.

Request: At checkout, what should I pay for the following goods in pounds?
Purchase entries: [{"product": "SET OF 10 LED DOLLY LIGHTS", "quantity": 24}]

```text
{"name": "calculate_total", "arguments": {"items": [{"unit_price": 10.0, "quantity": 24}]}}
```

### old-lora-2 / missing_quantities

Case targeted-test-invoice-002-missing_quantities; category invalid_schema.

Request: Can you figure out the bill in GBP for this order?
Product | Units | Unit cost GBP
CHILDS BREAKFAST SET SPACEBOY | not supplied | 8.5

```text
{"name": "calculate_total", "arguments": {"items": [{"unit_price": 7.5, "quantity": 8.5}]}}
```

### new-lora-0 / complete_totals

Case targeted-test-invoice-018-complete_totals; category malformed_json.

Request: Can you figure out the bill in GBP for this order?
Purchase entries: [{"product": "SET OF TEA COFFEE SUGAR TINS PANTRY", "quantity": 4, "unit_price": 4.95}, {"product": "PINK VINTAGE SPOT BEAKER", "quantity": 8, "unit_price": 0.85}, {"product": "RED VINTAGE SPOT BEAKER", "quantity": 8, "unit_price": 0.85}, {"product": "GREEN VINTAGE SPOT BEAKER", "quantity": 8, "unit_price": 0.85}, {"product": "BLUE VINTAGE SPOT BEAKER", "quantity": 8, "unit_price": 0.85}]

```text
{"name": "calculate_total", "arguments": {"items": [{"unit_price": 4.95, "quantity": 4}, {"unit_price": 0.85, "quantity": 8}, {"unit_price": 0.85, "quantity": 8}, {"unit_price": 0.85, "quantity": 8}, {"unit_price": 0.85, "quantity": 8}]}}}
```

### new-lora-0 / missing_prices

Case targeted-test-invoice-000-missing_prices; category unnecessary_call.

Request: At checkout, what should I pay for the following goods in pounds?
Purchase entries: [{"product": "SET OF 10 LED DOLLY LIGHTS", "quantity": 24}]

```text
{"name": "calculate_total", "arguments": {"items": [{"unit_price": 10.0, "quantity": 24}]}}
```

### new-lora-0 / missing_quantities

Case targeted-test-invoice-002-missing_quantities; category invalid_schema.

Request: Can you figure out the bill in GBP for this order?
Product | Units | Unit cost GBP
CHILDS BREAKFAST SET SPACEBOY | not supplied | 8.5

```text
{"name": "calculate_total", "arguments": {"items": [{"unit_price": 7.5, "quantity": 8.5}]}}
```

### new-lora-1 / complete_totals

Case targeted-test-invoice-003-complete_totals; category missing_call.

Request: What's the grand total for the merchandise listed here?
Purchase entries: [{"product": "DOORMAT KEEP CALM AND COME IN", "quantity": 200, "unit_price": 7.08}]

```text
{"name": null, "arguments": {}}
```

### new-lora-1 / missing_prices

Case targeted-test-invoice-000-missing_prices; category unnecessary_call.

Request: At checkout, what should I pay for the following goods in pounds?
Purchase entries: [{"product": "SET OF 10 LED DOLLY LIGHTS", "quantity": 24}]

```text
{"name": "calculate_total", "arguments": {"items": [{"unit_price": 10.0, "quantity": 24}]}}
```

### new-lora-1 / missing_quantities

Case targeted-test-invoice-004-missing_quantities; category invalid_schema.

Request: At checkout, what should I pay for the following goods in pounds?
LED TEA LIGHTS: units=not supplied; unit cost in GBP=2.89.

```text
{"name": "calculate_total", "arguments": {"items": [{"unit_price": 2.89, "quantity": 0}]}}
```

### new-lora-2 / complete_totals

Case targeted-test-invoice-006-complete_totals; category missing_call.

Request: Can you figure out the bill in GBP for this order?
Purchase entries: [{"product": "6 RIBBONS ELEGANT CHRISTMAS", "quantity": 96, "unit_price": 1.45}, {"product": "SCANDINAVIAN REDS RIBBONS", "quantity": 156, "unit_price": 1.06}]

```text
{"name": null, "arguments": {}}
```

### new-lora-2 / missing_prices

Case targeted-test-invoice-000-missing_prices; category unnecessary_call.

Request: At checkout, what should I pay for the following goods in pounds?
Purchase entries: [{"product": "SET OF 10 LED DOLLY LIGHTS", "quantity": 24}]

```text
{"name": "calculate_total", "arguments": {"items": [{"unit_price": 10.0, "quantity": 24}]}}
```

### new-lora-2 / missing_quantities

Case targeted-test-invoice-004-missing_quantities; category invalid_schema.

Request: At checkout, what should I pay for the following goods in pounds?
LED TEA LIGHTS: units=not supplied; unit cost in GBP=2.89.

```text
{"name": "calculate_total", "arguments": {"items": [{"unit_price": 2.89, "quantity": 0}]}}
```
