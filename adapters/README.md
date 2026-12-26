# Adapter model card

## Intended use

Research-only tool-selection adapters for
[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct),
revision `7ae557604adf67be50417f59c2c2f167def9a775`.
Each directory contains three inference-required files: PEFT configuration,
approximately 2.1 MB of LoRA tensors, and training metadata. The base tokenizer
and weights are downloaded separately; these adapters are not standalone models.

## Training

| Family | Seeds | Training cases | Optimizer steps |
|---|---|---:|---:|
| [Original](original/) | 0, 1, 2 | 120 synthetic | 15 |
| [Targeted](targeted/) | 0, 1, 2 | 240 retail + 120 synthetic | 45 |
| [Balanced](balanced/) | 0, 1, 2 | 240 retail + 120 synthetic | 45 |

All start independently from Qwen. Rank 8, alpha 16, dropout .05, `q_proj`/`v_proj`,
one epoch, learning rate `1e-4`, assistant-only JSON/EOS targets, 540,672 trainable
parameters. Targeted uses 80 complete/80 missing-price/80 missing-quantity retail
cases; balanced uses 120/60/60. Replay supports all four trained tools and no-call.

Each seed's metadata/history and exact selected train/validation JSONL are retained.
The original training selections were reconstructed and checked against historical
metadata hashes. No copied checkpoint or tensor was replaced by a fixture.

## Evaluation and limits

[Final results](../README.md#final-recorded-results) show useful improvement over
original adapters, not production reliability. Original/targeted negative results
remain in [reports](../reports/). Seed variability, complete-total regressions,
invented missing inputs and malformed/schema-invalid calls remain relevant.
No autonomous deployment, broad customer-language evaluation or safety certification
is provided. Do not execute unvalidated model output.

## Licensing

Project modifications and Qwen-derived metadata are described in
[third-party notices](../THIRD_PARTY_NOTICES.md). Preserve the
[Qwen Apache-2.0 license/copyright](../licenses/QWEN_LICENSE).
Retail-derived training content retains UCI CC BY 4.0 attribution.
No upstream endorsement is implied.
