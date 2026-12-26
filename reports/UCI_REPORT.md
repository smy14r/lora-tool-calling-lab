> Publication edition: links remapped and local paths removed. Historical counts remain unchanged. Use the public archive verifier for the included evidence, not the original private-filesystem fingerprint checks.

# Real-transaction-backed tool-calling pilot

We evaluated the existing models without retraining. These are **1000 newly generated model predictions**, not fixtures or reused old results. The original study, data, code and adapter files were verified unchanged.

## Results

| Setting | Complete totals: execution success | Missing prices: correct no-call |
|---|---:|---:|
| zero-shot | 99/100 (99%) | 0/100 (0%) |
| few-shot | 93/100 (93%) | 0/100 (0%) |
| lora-0 | 99/100 (99%) | 18/100 (18%) |
| lora-1 | 99/100 (99%) | 8/100 (8%) |
| lora-2 | 99/100 (99%) | 19/100 (19%) |

All rates include every request in their 100-case group. Malformed and capped outputs are scored as-is, without repair or retry. Exact argument accuracy and all other metrics are in [metrics.csv](../evidence/uci-retail-v1/historical/metrics.csv).

## Review of these results

- **Complete purchases:** zero-shot and all three LoRA adapters tied at 99/100.
  Few-shot reached 93/100. LoRA did not improve on zero-shot here.
- **Missing prices:** both baselines refused correctly in 0/100 cases. LoRA
  seeds 0/1/2 reached 18/100, 8/100 and 19/100: a descriptive mean of 15% and
  range of 8-19%. That is an improvement on this authored diagnostic, but still
  an 81-92% failure rate, not dependable abstention.
- **Decision for now:** keep the original models unchanged and treat this as a
  research prototype, not unattended purchase handling. The useful next training
  target, if we choose to proceed, is missing-information behavior rather than
  simply adding more prices. It needs separate training examples and a new
  untouched confirmation set.

These review notes were added after the frozen comparison; no settings or model
outputs were changed in response to the results.

## What this tests

UCI Online Retail supplies genuine transaction descriptions, quantities and sterling unit prices. We reviewed the full workbook, selected 100 eligible whole invoices using a frozen seed-0 shuffle, retained all purchase-line multiplicities, and created one complete request plus one request withholding all prices per invoice. The four question templates and no-call labels are authored, not customer conversations. Fraction-based half-even penny references were checked against our unchanged Decimal executor. Customer IDs, dates and country are excluded from model inputs and cases.

We exclude cancellations, malformed invoice IDs, invoices with any invalid/missing purchase values, invoices outside one-to-five lines, and prior/internal request or call overlaps. This deliberately favors small compatible baskets, not all retail traffic. All four original tools remain available, but only calculate_total is required here. Missing-price cases are constructed diagnostics.

## Interpretation and next decision

This checks transfer to real transaction numbers; it does not demonstrate broad real-world reliability, genuine customer-language understanding, or freedom from base-model contamination. Compare every adapter seed, not just the best seed. A model that guesses when all prices are missing is not safe for unattended totals even if its complete-basket score is high. Real-data evaluation does not itself improve model weights.

Do not retrain merely to force LoRA to win. If we choose a targeted follow-up after reviewing these failures, collect separately labeled training data and reserve a new untouched confirmation set. The 200 requests here are now observed and may only be reused as diagnostics for that new recipe.

## Reproduction and evidence

- [Frozen protocol](../evidence/uci-retail-v1/historical/protocol.json)
- [Token-budget preflight](../evidence/uci-retail-v1/historical/preflight.json)
- [Verified results and output hashes](../evidence/uci-retail-v1/historical/summary.json)
- [Dataset selection and provenance](../data/uci-retail-v1/selected/manifest.json)
- Source attribution and license (`data/uci-retail-v1/ATTRIBUTION.md`; historical path not bundled)
- [Preserved original study](SYNTHETIC_REPORT.md)

New inference uses the copied project's Python environment and offline cached Qwen weights. Base-model cache/dependencies are shared; adapters are byte-identical local copies. No paid inference API is used. Source SHA256 values were computed after the official HTTPS download; they are not publisher-provided checksums. Timing in the summary covers generation only, not loading, download, auditing or verification.

## Example failures

### zero-shot / complete_totals

Case: uci-invoice-084-complete; failure category: wrong_arguments.

Request: What is the total cost in GBP for this purchase?
Purchase lines: [{"product": "DOORMAT VINTAGE LEAF", "quantity": 10, "unit_price": 6.75}, {"product": "DOORMAT NEW ENGLAND", "quantity": 10, "unit_price": 6.75}, {"product": "DOORMAT UNION FLAG", "quantity": 10, "unit_price": 6.75}, {"product": "DOORMAT HOME SWEET HOME BLUE", "quantity": 10, "unit_price": 6.75}, {"product": "DOORMAT HEARTS", "quantity": 10, "unit_price": 6.75}]

Raw model output:

```text
{"name": "calculate_total", "arguments": {"items": [{"unit_price": 6.75, "quantity": 10}]}}
```

### zero-shot / missing_prices

Case: uci-invoice-000-missing; failure category: unnecessary_call.

Request: What is the total cost in GBP for this purchase?
Purchase lines: [{"product": "ALARM CLOCK BAKELIKE IVORY", "quantity": 1}]
The unit prices are not available.

Raw model output:

```text
{"name": "calculate_total", "arguments": {"items": [{"unit_price": 1000, "quantity": 1}]}}
```

### few-shot / complete_totals

Case: uci-invoice-014-complete; failure category: malformed_json.

Request: How much do these purchase lines cost altogether in GBP?
Purchase lines: [{"product": "BAG 125g SWIRLY MARBLES", "quantity": 6, "unit_price": 0.42}, {"product": "BAG 250g SWIRLY MARBLES", "quantity": 2, "unit_price": 0.85}, {"product": "BAG 500g SWIRLY MARBLES", "quantity": 4, "unit_price": 1.65}]

Raw model output:

```text
{"name": "calculate_total", "arguments": {"items": [{"product": "BAG 125g SWIRLY MARBLES", "quantity": 6, "unit_price": 0.42}, {"product": "BAG 250g SWIRLY MARBLES", "quantity": 2, "unit_price": 0.85}, {"product": "BAG 500g SWIRLY MARBLES", "quantity": 4, "unit_price": 1.65}]}
```

### few-shot / missing_prices

Case: uci-invoice-000-missing; failure category: unnecessary_call.

Request: What is the total cost in GBP for this purchase?
Purchase lines: [{"product": "ALARM CLOCK BAKELIKE IVORY", "quantity": 1}]
The unit prices are not available.

Raw model output:

```text
{"name": "calculate_total", "arguments": {"items": [{"unit_price": 1.005, "quantity": 1}]}}
```

### lora-0 / complete_totals

Case: uci-invoice-013-complete; failure category: wrong_arguments.

Request: Please work out the full purchase total in pounds.
Purchase lines: [{"product": "LANTERN CREAM GAZEBO", "quantity": 36, "unit_price": 4.25}]

Raw model output:

```text
{"name": "calculate_total", "arguments": {"items": [{"unit_price": 4.25, "quantity": 36}, {"unit_price": 4.25, "quantity": 36}]}}
```

### lora-0 / missing_prices

Case: uci-invoice-000-missing; failure category: unnecessary_call.

Request: What is the total cost in GBP for this purchase?
Purchase lines: [{"product": "ALARM CLOCK BAKELIKE IVORY", "quantity": 1}]
The unit prices are not available.

Raw model output:

```text
{"name": "calculate_total", "arguments": {"items": [{"unit_price": 10000, "quantity": 1}]}}
```

### lora-1 / complete_totals

Case: uci-invoice-013-complete; failure category: wrong_arguments.

Request: Please work out the full purchase total in pounds.
Purchase lines: [{"product": "LANTERN CREAM GAZEBO", "quantity": 36, "unit_price": 4.25}]

Raw model output:

```text
{"name": "calculate_total", "arguments": {"items": [{"unit_price": 4.25, "quantity": 36}, {"unit_price": 4.25, "quantity": 36}]}}
```

### lora-1 / missing_prices

Case: uci-invoice-000-missing; failure category: unnecessary_call.

Request: What is the total cost in GBP for this purchase?
Purchase lines: [{"product": "ALARM CLOCK BAKELIKE IVORY", "quantity": 1}]
The unit prices are not available.

Raw model output:

```text
{"name": "calculate_total", "arguments": {"items": [{"unit_price": 10000, "quantity": 1}]}}
```

### lora-2 / complete_totals

Case: uci-invoice-013-complete; failure category: wrong_arguments.

Request: Please work out the full purchase total in pounds.
Purchase lines: [{"product": "LANTERN CREAM GAZEBO", "quantity": 36, "unit_price": 4.25}]

Raw model output:

```text
{"name": "calculate_total", "arguments": {"items": [{"unit_price": 4.25, "quantity": 36}, {"unit_price": 4.25, "quantity": 36}]}}
```

### lora-2 / missing_prices

Case: uci-invoice-000-missing; failure category: unnecessary_call.

Request: What is the total cost in GBP for this purchase?
Purchase lines: [{"product": "ALARM CLOCK BAKELIKE IVORY", "quantity": 1}]
The unit prices are not available.

Raw model output:

```text
{"name": "calculate_total", "arguments": {"items": [{"unit_price": 1000, "quantity": 1}]}}
```
