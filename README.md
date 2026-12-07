# HIF-ADR

## Environment

Tested with Python 3.12, PyTorch 2.6.0, and PyTorch Geometric 2.6.1 on Linux with CUDA.

```bash
conda create -n hif-adr python=3.12 -y
conda activate hif-adr

# Replace cu124 with your CUDA version (e.g., cu118, cu124, cu126, or cpu)
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install torch-geometric==2.6.1 pyg_lib -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
pip install -r requirements.txt
```

## Inputs

- [Experiment data](data/README.md)
- [Meta-Llama-3-8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B) → `inputs/models/Meta-Llama-3-8B/`
- [MoLFormer-XL-both-10pct](https://huggingface.co/ibm-research/MoLFormer-XL-both-10pct) → `inputs/models/MoLFormer-XL-both-10pct/`

[configs/data.yaml](configs/data.yaml)

## Training and evaluation

```bash
python -m src.run_encoding
python -m src.build_case_graphs
python -m src.build_random_split
python -m src.train --output work/runs/hif_adr
python -m src.evaluate --checkpoint work/runs/hif_adr/model.pt --output work/runs/hif_adr/test.json
```

<details>
<summary>Baselines and ablations</summary>

```bash
python -m src.baselines.drug_adr_freq --output work/runs/drug_adr_freq
for method in mlp transformer gat rgcn; do
    run="work/runs/$method"
    python -m src.baselines.train --model "$method" --output "$run"
    python -m src.baselines.evaluate --checkpoint "$run/model.pt" --output "$run/test.json"
done
for variant in without_regimen only_ps; do
    run="work/runs/$variant"
    python -m src.train --variant "$variant" --output "$run"
    python -m src.evaluate --checkpoint "$run/model.pt" --output "$run/test.json"
done
```

</details>

<details>
<summary>2026Q1 temporal validation</summary>

```bash
python -m experiments.temporal.run_encoding
python -m experiments.temporal.build_case_graphs
python -m experiments.temporal.evaluate --runs-root work/runs --output work/temporal_metrics.json
```

</details>

[LLM comparison on 10,000 cases](experiments/llm_10000/README.md)

## Authors

Min Li, Shifang Tang, Tingyin Chen, Junlong Ma, Xuehong Wu
