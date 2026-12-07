# Experiment data

[Data archive](https://github.com/Shifang-Tang/HIF-ADR/releases/latest)

## Download and extract (run from the HIF-ADR project root)

```bash
mkdir -p release_assets
for part in common $(seq 2015 2025) 2026Q1; do
    curl -fL "https://github.com/Shifang-Tang/HIF-ADR/releases/latest/download/data_${part}.zip" \
        -o "release_assets/data_${part}.zip"
    python -m zipfile -e "release_assets/data_${part}.zip" .
done
```

## Files

| Location | Files |
| --- | --- |
| Data root | `case_splits.parquet`, `drug_vocab.csv`, `smiles_vocab.csv`, `indication_vocab.csv`, `label_pt.csv` |
| Each year from `2015/` to `2025/`, and `2026Q1/` | `case.csv`, `drug_context.csv`, `drug_context_index.csv`, `drug_indication_index.csv`, `case_label_index.csv`, `case_structural_features.csv` |
| Additional files in `2026Q1/` | `drug_vocab.csv`, `smiles_vocab.csv`, `indication_vocab.csv`, `label_pt_union.csv`, `case_label_truth_index.csv`, `report_dates.csv`, `new_pt.csv` |
