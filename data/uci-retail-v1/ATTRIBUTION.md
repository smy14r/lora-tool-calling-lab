> Publication edition: links remapped and local paths removed. Historical counts remain unchanged. Use the public archive verifier for the included evidence, not the original private-filesystem fingerprint checks.

# UCI Online Retail attribution

Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository.
DOI: https://doi.org/10.24432/C5BW33

Creator: Daqing Chen. Official source:
https://archive.ics.uci.edu/dataset/352/online+retail

License: [Creative Commons Attribution 4.0 International (CC BY 4.0)](
https://creativecommons.org/licenses/by/4.0/).
The [legal text](https://creativecommons.org/licenses/by/4.0/legalcode) governs reuse.

The original archive/workbook were downloaded directly from UCI over HTTPS.
[Download metadata](source/download.json) records locally computed checksums and
archive CRC verification, not publisher-supplied authentication checksums.

## Modifications

Select compatible whole non-cancellation invoices with one to five valid purchase
lines; retain original line multiplicity, product descriptions, quantities and
unit prices. Reject any invoice with invalid/missing values; omit customer IDs,
dates and country from model inputs and derived cases. Author four question
templates, independently calculate half-even penny references, and create a
paired diagnostic that withholds every unit price. Record source workbook row
numbers in the local selection manifest for reproducibility.

This is real-transaction-backed evaluation, **not original customer requests or
retailer-provided tool-call labels**. The missing-price questions are constructed
diagnostics. Do not publish the raw workbook or its customer identifiers as model
examples; the public license is not a blanket privacy-consent grant.
