# Data and dependencies

The MIT license applies to original project code and documentation. Source data and third-party packages retain their own terms.

The frozen input panel in `revisions/r2/inputs/D0_PANEL.json` contains bank-level financial fields. It preserves the input checksum used by the experiment. The R2 comparison selects US FDIC observations on three development dates, as specified in [the configuration](revisions/r2/experiment/spec.json). Rows tagged `v4_frozen` in the input panel belong to an earlier collection. The US public data source is [FDIC BankFind Suite](https://banks.data.fdic.gov/bankfind-suite/financialreporting).

Network obligations and shocks are simulated. The derived metrics do not report observed bilateral exposures. Third-party Python packages are listed in the requirements files and can be installed from their original distributions.
