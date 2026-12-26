# Reproduction and archive scope

Run all commands from the clone root. The internal Python package remains
`reliable_tool_calling_lora`; the distribution/repository is `lora-tool-calling-lab`.
No sibling project, shared virtualenv or model-cache symlink is needed.

## Levels of reproduction

1. **Offline scoring/integrity:** `verify-archive --root .` reexecutes the saved
   raw outputs using the project tools. No Qwen download or inference happens.
2. **Model smoke:** the training-split command in the [README](README.md) verifies
   loading/inference, not a reliability claim.
3. **Historical benchmark replay:** [replay_balanced.py](scripts/replay_balanced.py)
   generates 1,600 predictions from the eight fixed settings on an observed test.
4. **Retraining:** `tool-calling train-lora` consumes the published train/validation
   splits and starts from the pinned base. It does not use test results to choose
   a checkpoint. This is expensive and not run by CI.
5. **New independent evidence:** requires a newly frozen dataset and decision rule;
   rerunning the published test does not provide it.

Historical versions: Python 3.13.6, PyTorch 2.16.0, Transformers 4.57.6,
PEFT 0.22.0 and Accelerate 1.16.0. Adapter/run metadata is authoritative for
each artifact. [requirements-experiment.txt](requirements-experiment.txt) records
the four primary ML package versions; it is not a complete dependency lock or
a guarantee those builds are available on every platform.
The package manifest allows compatible versions for ordinary use.
MPS/hardware/backend differences and numerical nondeterminism can affect outputs.

After the pinned model has been downloaded, use
`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` to prevent network access during model
loading. Inference uses no remote code and no authentication token.
Model weights are placed in the ignored `models/huggingface` cache.

## Dataset provenance

The included JSONL files are sufficient for evaluation/retraining. To inspect or
rebuild UCI selections from raw transactions:

```bash
python scripts/download_retail.py
tool-calling prepare-uci \
  --source "data/uci-retail-v1/source/Online Retail.xlsx" \
  --prior-data data --output runs/rebuilt-uci
```

The downloader checks the recorded archive/workbook SHA256 values and ZIP CRC.
These are locally observed checksums, **not publisher-signed authentication**.
Read [UCI attribution](data/uci-retail-v1/ATTRIBUTION.md) before reuse.
The raw workbook contains customer-related columns: keep it local and ignored.
Targeted/balanced builders are available in
[targeted_data.py](src/reliable_tool_calling_lora/targeted_data.py) and
[balanced_data.py](src/reliable_tool_calling_lora/balanced_data.py);
they use the prior case sets and blocked products. Their existing frozen
manifests record selected source rows and exclusions. Rebuilding known selections
is not a way to restore unseen test status.

## Publication transformations

- Source/tests and actual raw cases, predictions, results, metrics JSON and
  generation diagnostics were copied from the completed experiments.
- All nine small adapter weight files are included byte-for-byte. Duplicate
  tokenizers/checkpoints and base weights were omitted.
- Adapter/run/historical metadata was path-sanitized; historical CSV formatting
  was retained apart from path removal. Original private-filesystem fingerprint
  audits cannot be rerun against this new layout.
- The original 120-case training selection was reconstructed with the existing
  round-robin selector; its hash matches the original adapter metadata.
- A new [public checksum index](evidence/index.json) binds the included files.
  `original_source_files_sha256` retains pre-publication hashes for provenance,
  not a promise that sanitized metadata retains its old hash.
- Historical report links were remapped where artifacts exist; unbundled paths
  are marked. The original synthetic report/summary is retained, but its
  3,985 raw predictions are **not** part of the 5,100-prediction public archive.
- Local training orchestration/snapshot scripts were not copied: the public CLI
  and replay script do not depend on the original machine.

## Checks and limitations

CI runs unit tests (including Torch tests), lint, formatting, strict source typing,
archive verification and a wheel build. It does not train or run inference.
Offline verification checks token counts/budget flags and stored prompt messages;
it does not re-decode token IDs or independently prove when training occurred.
The saved training histories and historical verification records are evidence,
not a substitute for independently retraining the experiment.

Test expectations cover strict JSON, malformed/unsupported calls, missing inputs,
real reference execution, split exclusions, training masks/gradients and paired
guards. Only freshly frozen data can support a new generalization claim.
