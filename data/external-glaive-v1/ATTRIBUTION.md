> Publication edition: links remapped and local paths removed. Historical counts remain unchanged. Use the public archive verifier for the included evidence, not the original private-filesystem fingerprint checks.

# Glaive external compatibility selection

Source: GlaiveAI's [glaive-function-calling-v2 dataset](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2),
revision `e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac`.
The retained [original dataset card](source/README.md) declares Apache-2.0.
The [license text](source/LICENSE) is included.

The large original JSON is unchanged, downloaded from the pinned source, SHA256
`e9b5d671812b5ca2fbd7b625a37d5c99a19576c37252cdc806defe256aea6dad`.
It is excluded from source control and can be downloaded again.

**Modified derivative:** [selected/cases.jsonl](selected/cases.jsonl) extracts row 101797,
user turn 0. Its request wording is unchanged apart from surrounding whitespace.
The original `calculate_total_cost` function is renamed `calculate_total`;
item `price` is renamed `unit_price`; non-arithmetic product names are removed;
and available tools are replaced by the study's four frozen tools.
An independent decimal reference total is checked against the source response and
local executor. The [manifest](selected/manifest.json) records original arguments,
schema, response, selection exclusions, hashes, and all adaptations.

This is a one-case, compatibility-selected external synthetic check, not native
benchmark scoring, independent population evidence, or adequate external validation.
