# Third-party notices

The [MIT license](LICENSE) covers project-authored code and documentation, not
third-party models or dataset-derived content.

## Qwen

Base: [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct),
revision `7ae557604adf67be50417f59c2c2f167def9a775`.
Copyright 2024 Alibaba Cloud. Apache License 2.0; the complete upstream license
and copyright notice are retained in [QWEN_LICENSE](licenses/QWEN_LICENSE).
Base weights are downloaded separately, not redistributed here.

The bundled adapters are project-trained modifications for tool selection;
their metadata includes the upstream chat template. Retain the upstream notice
and license when redistributing these Qwen-derived artifacts. Neither Qwen nor
Alibaba Cloud endorses this project.

## UCI Online Retail

Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository.
[DOI: 10.24432/C5BW33](https://doi.org/10.24432/C5BW33).
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode).

Derived requests and their recorded outputs contain licensed product
descriptions/transaction values. Whole eligible invoices were filtered;
customer/invoice identifiers, dates and country were removed from model cases.
Questions and tool-call labels were authored; prices/quantities were withheld
to create missing-information diagnostics. These are **not customer conversations**.
Details: [initial](data/uci-retail-v1/ATTRIBUTION.md),
[targeted](data/targeted-retail-v1/ATTRIBUTION.md),
[balanced](data/balanced-retail-v1/ATTRIBUTION.md) attribution.
No endorsement is implied. Raw downloads are excluded; a public license does
not establish privacy consent for customer identifiers.

## Glaive

One adapted, shopping-total example from `glaiveai/glaive-function-calling-v2`,
revision `e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac`, is included for historical
compatibility testing, not training. The retained upstream card declares
Apache-2.0. See [attribution](data/external-glaive-v1/ATTRIBUTION.md),
[source card](data/external-glaive-v1/source/README.md) and
[license](data/external-glaive-v1/source/LICENSE).
Function/field names and supplied tools were adapted; this one example is not
broad external validation. The full source dataset is not bundled.

## Dependencies

Installed dependencies retain their own licenses. Installing the project does
not relicense PyTorch, Transformers, PEFT, Accelerate, jsonschema or openpyxl.
