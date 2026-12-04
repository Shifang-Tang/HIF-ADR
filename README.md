# HIF-ADR

## Environment (PowerShell 7, Python 3.12)

```powershell
python -m venv .venv
$py = if ($IsWindows) { ".\.venv\Scripts\python.exe" } else { "./.venv/bin/python" }
& $py -m pip install -r requirements.txt
```

[PyTorch 2.6.0 CUDA installation](https://pytorch.org/get-started/previous-versions/#v260)

## Inputs

- [Experiment data](data/README.md)
- [Meta-Llama-3-8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B) → `inputs/models/Meta-Llama-3-8B/`
- [MoLFormer-XL-both-10pct](https://huggingface.co/ibm-research/MoLFormer-XL-both-10pct) → `inputs/models/MoLFormer-XL-both-10pct/`

[configs/data.yaml](configs/data.yaml)

## Training and evaluation

```powershell
& $py -m src.run_encoding
& $py -m src.build_case_graphs
& $py -m src.build_random_split
& $py -m src.train --output work/runs/hif_adr
& $py -m src.evaluate --checkpoint work/runs/hif_adr/model.pt --output work/runs/hif_adr/test.json
```

<details>
<summary>Baselines and ablations</summary>

```powershell
& $py -m src.baselines.drug_adr_freq --output work/runs/drug_adr_freq
foreach ($method in "mlp", "transformer", "gat", "rgcn") {
    $run = "work/runs/$method"
    & $py -m src.baselines.train --model $method --output $run
    & $py -m src.baselines.evaluate --checkpoint "$run/model.pt" --output "$run/test.json"
}
foreach ($variant in "without_regimen", "only_ps") {
    $run = "work/runs/$variant"
    & $py -m src.train --variant $variant --output $run
    & $py -m src.evaluate --checkpoint "$run/model.pt" --output "$run/test.json"
}
```

</details>

<details>
<summary>2026Q1 temporal validation</summary>

```powershell
& $py -m experiments.temporal.run_encoding
& $py -m experiments.temporal.build_case_graphs
& $py -m experiments.temporal.evaluate --runs-root work/runs --output work/temporal_metrics.json
```

</details>

[LLM comparison on 10,000 cases](experiments/llm_10000/README.md)

## Authors

Min Li, Shifang Tang, Tingyin Chen, Junlong Ma, Xuehong Wu
