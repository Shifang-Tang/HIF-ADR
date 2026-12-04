"""Train the main model and four baselines, select on full validation, and evaluate rankings."""

import math
import os
import random
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from src.baselines.models import build_model as build_baseline
from src.metrics import KS, ranking_sums
from src.models.hif_adr import HIFADR
from src.settings import digest, write_json

from .batching import annual_batches
from .data import check_encoders, encoder_identity, stable_validation_indices
from .losses import (
    build_pairwise_ranking_context,
    distribution_balanced_loss_elements,
    distribution_balanced_repeat_rate,
    pairwise_ranking_loss_chunk,
)


def save_checkpoint(path, record):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as fp:
        tmp = Path(fp.name)
    try:
        torch.save(record, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def make_model(name, config, metadata, count):
    if name == "hif_adr":
        return HIFADR(metadata, count, config)
    params = SimpleNamespace(**config)
    params.model = name
    params.transformer_attention_budget = config["attention_budget"]
    return build_baseline(params, count)


def classifier_loss(logits, targets, frequencies, train_cases, cfg):
    """Combine full-label DB-Focal with two ranking losses on the highest-scoring hard negatives."""
    repeat = distribution_balanced_repeat_rate(targets, frequencies)
    classification = distribution_balanced_loss_elements(
        logits, targets, frequencies, train_cases, repeat
    ).mean()
    k = min(int(cfg["hard_negatives"]), logits.size(1))
    if k == 0 or targets.all():
        return classification
    rows, labels = targets.nonzero(as_tuple=True)
    positive = logits[rows, labels]
    with torch.no_grad():
        negative_idx = logits.detach().masked_fill(targets, -torch.inf).topk(k, dim=1).indices
        valid = ~targets.gather(1, negative_idx)
    negative = logits.gather(1, negative_idx)
    context = build_pairwise_ranking_context(
        positive.detach(), rows, negative.detach(), valid, cfg["ranking_ks"]
    )
    ranknet, weighted = pairwise_ranking_loss_chunk(
        positive, negative, valid, context.negative_ranks, context
    )
    return classification + float(cfg["lambda_rank"]) * (ranknet + weighted) / 2


def rank_labels(logits, k):
    if not torch.isfinite(logits).all():
        raise ValueError("The model produced non-finite label scores")
    return torch.argsort(logits, dim=1, descending=True, stable=True)[:, :k]


@torch.inference_mode()
def evaluate(model, labels, cohort, rows, size, device, **limits):
    if len(rows) == 0:
        raise ValueError("The evaluation set is empty")
    model.eval()
    local = {name: i for i, name in enumerate(cohort.labels)}
    mapping = torch.tensor([local.get(name, -1) for name in labels], device=device)
    sums = Counter()
    for batch in cohort.loader(rows, size, **limits):
        batch = batch.to(device)
        order = rank_labels(model(batch).float(), max(KS))
        sums.update(ranking_sums(order, batch["case"].y, mapping))
    return {"cases": len(rows), **{key: value / len(rows) for key, value in sums.items()}}


def restore_model(record, cohort, device, historical=True):
    if historical and (record["data_identity"] != cohort.identity or record["labels"] != cohort.labels):
        raise ValueError("Checkpoint differs from the historical data or label order")
    check_encoders(record["encoders"], cohort)
    model = make_model(record["model"], record["config"], cohort.metadata, len(record["labels"])).to(device)
    model.load_state_dict(record["state_dict"], strict=True)
    return model.eval()


def fit(name, ablation, cfg, cohort, destination, device, resume):
    root = Path(destination)
    latest = root / "latest.pt"
    final = root / "model.pt"
    if not resume and any(p.name != ".run.lock" for p in root.iterdir()):
        raise FileExistsError("The output directory already contains files; use a new directory or --resume")
    training, val = cohort.rows["train"], cohort.rows["validation"]
    if not len(training) or not len(val):
        raise ValueError("Training and validation sets must both contain cases")
    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    batch_size, block_size = int(cfg["batch_size"]), int(cfg["shuffle_block_size"])
    eval_size = int(cfg["evaluation_batch_size"])
    limits = {"max_nodes": int(cfg["graph_microbatch_max_nodes"]),
              "max_edges": int(cfg["graph_microbatch_max_edges"])}
    if min(batch_size, eval_size, *limits.values(), cfg["epochs"], cfg["monitor_cases"], cfg["patience"]) < 1:
        raise ValueError("Batch sizes, graph budgets, epochs, monitoring cases, and patience must be positive")
    batches = annual_batches(training, cohort.offsets, batch_size, block_size, seed, 0)
    monitor = val[stable_validation_indices(len(val), cfg["monitor_cases"])]
    common = {
        "model": name,
        "ablation": ablation,
        "config": cfg,
        "labels": cohort.labels,
        "data_identity": cohort.identity,
        "encoders": encoder_identity(cohort),
    }
    run_id = digest(common)
    if final.exists() and resume:
        if torch.load(final, weights_only=True, map_location="cpu")["run_id"] != run_id:
            raise ValueError("Completed model parameters or inputs differ from the current run")
        return final
    model = make_model(name, cfg, cohort.metadata, len(cohort.labels)).to(device)
    if name == "hif_adr":
        torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    steps = cfg["epochs"] * len(batches)
    warm = max(1, int(steps * cfg["warmup_ratio"]))

    def factor(step):
        if step < warm:
            return (step + 1) / warm
        return (1 + math.cos(math.pi * min(1, (step - warm) / max(1, steps - warm)))) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    amp = device.type == "cuda" and cfg.get("amp", True) and name != "transformer"
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=1024.0)
    frequencies = cohort.frequencies(training).to(device) if name == "hif_adr" else None
    start, candidates, stale, history = 0, [], 0, []
    if resume and latest.exists():
        state = torch.load(latest, weights_only=True, map_location="cpu")
        if state["run_id"] != run_id:
            raise ValueError("Checkpoint configuration, case splits, or label order differ")
        model.load_state_dict(state["state_dict"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start, candidates, stale, history = (state[k] for k in ("epoch", "candidates", "stale", "history"))
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        del state
    for epoch in range(start + 1, cfg["epochs"] + 1):
        if stale >= cfg["patience"]:
            break
        batches = annual_batches(training, cohort.offsets, batch_size, block_size, seed, epoch - 1)
        model.train()
        for logical in batches:
            opt.zero_grad(set_to_none=True)
            for batch in cohort.loader(logical, batch_size, **limits):
                batch = batch.to(device)
                truth = batch["case"].y
                with torch.autocast(device_type=device.type, enabled=amp):
                    logits = model(batch).float()
                if name == "hif_adr":
                    loss = classifier_loss(logits, truth, frequencies, len(training), cfg)
                else:
                    loss = F.binary_cross_entropy_with_logits(logits, truth.float())
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Epoch {epoch} training loss is non-finite")
                scaler.scale(loss * (len(truth) / len(logical))).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale:
                scheduler.step()
        metrics = evaluate(model, cohort.labels, cohort, monitor, eval_size, device, **limits)
        score = metrics["ndcg@10"]
        stale = 0 if not candidates or score > candidates[0][0] else stale + 1
        old = candidates
        entry = (score, metrics["map@10"], epoch)
        candidates = sorted(old + [entry], key=lambda row: (-row[0], -row[1], row[2]))[:3]
        if entry in candidates:
            save_checkpoint(root / f"candidate-{epoch}.pt", model.state_dict())
        history.append({"epoch": epoch, **metrics})
        save_checkpoint(
            latest,
            {
                "epoch": epoch,
                "run_id": run_id,
                "state_dict": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                "history": history,
                "candidates": candidates,
                "stale": stale,
            },
        )
        for item in old:
            if item not in candidates:
                (root / f"candidate-{item[2]}.pt").unlink(missing_ok=True)
        print(f"Epoch {epoch}: monitoring validation NDCG@10 = {score:.6f}", flush=True)
    validation = []
    for _, _, epoch in candidates:
        model.load_state_dict(
            torch.load(root / f"candidate-{epoch}.pt", weights_only=True, map_location="cpu")
        )
        validation.append({"epoch": epoch, **evaluate(model, cohort.labels, cohort, val, eval_size, device, **limits)})
    chosen = max(validation, key=lambda r: (r["ndcg@10"], r["map@10"], -r["epoch"]))["epoch"]
    weights = torch.load(root / f"candidate-{chosen}.pt", weights_only=True, map_location="cpu")
    write_json(root / "validation.json", {"selected_epoch": chosen, "monitor": history, "full": validation})
    save_checkpoint(final, {**common, "run_id": run_id, "epoch": chosen, "state_dict": weights})
    return final
