# Targeted retail data attribution

Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5BW33

Creator: Daqing Chen. License:
[Creative Commons Attribution 4.0 International (CC BY 4.0)](
https://creativecommons.org/licenses/by/4.0/).

This derivative reuses the [official downloaded workbook and attribution](
../uci-retail-v1/ATTRIBUTION.md). The source is historical retail transactions,
not current customer traffic or original customer questions.

Modifications: select compatible whole invoices; reserve test invoices before
training; exclude products observed in the earlier UCI study; keep fresh invoice
rows and product descriptions disjoint between train/validation/test. Author
distinct question wordings in JSON, prose and table formats. Withhold every unit
price or every quantity in missing-information variants, using omitted fields or
null values. Independently calculate half-even penny totals for complete cases.
Customer IDs, dates and country are not included in model inputs or derived cases.

The combined training set intentionally replays the project's original 120
synthetic training examples. Combined validation similarly reuses its 40 original
validation examples. No original test examples are replayed in training or
validation. These reused validation examples are not independent evidence.

The [manifest](manifest.json) records all adaptations and source row provenance.
No broad customer-language reliability or pretraining-contamination claim is made.
