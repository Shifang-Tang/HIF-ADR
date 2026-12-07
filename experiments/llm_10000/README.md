# Supplementary Table S1: LLM comparison

[Main model training](../../README.md#training-and-evaluation) · [API environment variables](.env.example) · [Model parameters](models.yaml) · [Prompt](prompts/top20.txt)

## Fixed 10,000-case subset and HIF-ADR evaluation

```bash
subset="work/llm/subset.sqlite"
python -m experiments.llm_10000.prepare_subset --output "$subset"
python -m experiments.llm_10000.evaluate_hif_subset --subset "$subset" --checkpoint work/runs/hif_adr/model.pt --output work/llm/hif_adr.json
```

`membership_sha256`: `adc0697f52dbd16b1bfd546ac12851e702f8b20a280441c223bbe9a690c5598b`

## LLM prediction and evaluation

```bash
subset="work/llm/subset.sqlite"
for model in DeepSeek GLM Qwen; do
    pred="work/llm/$model.sqlite"
    python -m experiments.llm_10000.predict_top20 --subset "$subset" --model "$model" --output "$pred"
    python -m experiments.llm_10000.evaluate_top20 --subset "$subset" --predictions "$pred" --output "work/llm/$model.json"
done
```

[PT matching rules](pt_name_rules_v2.json)
