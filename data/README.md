# Experiment data

[Data archives (available after release)](https://github.com/Shifang-Tang/HIF-ADR/releases/latest)

## Download and extract (run from the HIF-ADR project root)

```powershell
New-Item -ItemType Directory -Path release_assets -Force | Out-Null
foreach ($part in @("common") + (2015..2025) + @("2026Q1")) {
    Invoke-WebRequest -Uri "https://github.com/Shifang-Tang/HIF-ADR/releases/latest/download/data_$part.zip" -OutFile "release_assets/data_$part.zip" -ErrorAction Stop
    python -m zipfile -e "release_assets/data_$part.zip" .
}
```

## Files

| Location | Files |
| --- | --- |
| Data root | `case_splits.parquet`, `drug_vocab.csv`, `smiles_vocab.csv`, `indication_vocab.csv`, `label_pt.csv` |
| Each year from `2015/` to `2025/`, and `2026Q1/` | `case.csv`, `drug_context.csv`, `drug_context_index.csv`, `drug_indication_index.csv`, `case_label_index.csv`, `case_structural_features.csv` |
| Additional files in `2026Q1/` | `drug_vocab.csv`, `smiles_vocab.csv`, `indication_vocab.csv`, `label_pt_union.csv`, `case_label_truth_index.csv`, `report_dates.csv`, `new_pt.csv` |
