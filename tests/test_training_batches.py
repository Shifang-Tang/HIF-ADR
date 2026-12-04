"""Check original sampling boundaries, complete graph packing, and resumed training."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch_geometric.data import HeteroData

from src.settings import ROOT, read_config
from src.training import engine
from src.training.batching import annual_batches, graph_slices
from src.training.data import Cohort


@pytest.mark.parametrize("epoch,expected", [
    (0, [[5, 6], [7, 8], [11, 12], [9, 10], [0, 1], [2, 3], [4]]),
    (1, [[9, 10], [4], [11, 12], [5, 6], [7, 8], [0, 1], [2, 3]]),
])
def test_original_annual_block_order(epoch, expected):
    rows = np.array([0, 2, 3, 7, 8, 10, 11, 13, 14, 16, 17, 21, 24])
    rng = torch.get_rng_state().clone()
    batches = annual_batches(rows, np.array([0, 10, 20, 30]), 2, 4, 42, epoch)
    assert [batch.tolist() for batch in batches] == [rows[batch].tolist() for batch in expected]
    assert torch.equal(torch.get_rng_state(), rng)


def test_graph_budgets_keep_exact_limits_and_oversized_cases():
    nodes, edges = np.array([3, 4, 10, 2, 2, 1]), np.array([4, 6, 1, 5, 4, 1])
    sections = list(graph_slices(nodes, edges, 7, 9))
    assert [(s.start, s.stop) for s in sections] == [(0, 1), (1, 2), (2, 3), (3, 5), (5, 6)]
    assert list(graph_slices(np.array([3, 4]), np.array([4, 5]), 7, 9)) == [slice(0, 2)]


class TinyCohort(Cohort):
    def __init__(self):
        self.labels = [f"PT-{i}" for i in range(20)]
        self.metadata, self.identity = ([], []), "tiny"
        self.offsets = np.array([0, 7, 16])
        self.rows = {"train": np.r_[0:5, 7:14], "validation": np.array([5, 6, 14, 15])}
        self.graphs = []
        for i in range(16):
            graph = HeteroData()
            graph["case"].x = torch.tensor([[i / 16]], dtype=torch.float32)
            graph["case"].y = torch.zeros((1, 20), dtype=torch.bool)
            graph["case"].y[0, i] = True
            graph["case"].CASEID = torch.tensor([i])
            self.graphs.append(graph)

    def component_counts(self, rows):
        return np.ones(len(rows), dtype=np.int64), np.zeros(len(rows), dtype=np.int64)

    def frequencies(self, rows):
        return torch.bincount(torch.from_numpy(rows), minlength=len(self.labels))


def test_loader_preserves_order_and_global_rng():
    cohort = TinyCohort()
    rng = torch.get_rng_state().clone()
    batches = list(cohort.loader(cohort.rows["train"], 4, max_nodes=3, max_edges=1))
    assert [b["case"].CASEID.tolist() for b in batches] == [
        [0, 1, 2], [3], [4, 7, 8], [9], [10, 11, 12], [13],
    ]
    assert torch.equal(torch.get_rng_state(), rng)


def test_cohort_component_counts_keep_requested_order():
    cohort = Cohort.__new__(Cohort)
    cohort.offsets = np.array([0, 3, 7])
    cohort.parts = [SimpleNamespace(component_counts=lambda r: (r + 10, r + 20)),
                    SimpleNamespace(component_counts=lambda r: (r + 30, r + 40))]
    nodes, edges = cohort.component_counts(np.array([5, 0, 6, 2]))
    assert nodes.tolist() == [32, 10, 33, 12] and edges.tolist() == [42, 20, 43, 22]


@pytest.mark.parametrize("name", ["hif_adr", "mlp"])
def test_resume_preserves_dropout_weights_history_and_scheduler(tmp_path, monkeypatch, name):
    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.Sequential(torch.nn.Linear(1, 8), torch.nn.Dropout(0.3), torch.nn.Linear(8, 20))

        def forward(self, batch):
            return self.layers(batch["case"].x)

    monkeypatch.setattr(engine, "make_model", lambda *args: TinyModel())
    monkeypatch.setattr(engine, "encoder_identity", lambda _: {})
    cfg = read_config(ROOT / "configs" / "hif_adr.yaml")
    cfg.update(epochs=3, batch_size=4, shuffle_block_size=8, evaluation_batch_size=3,
               graph_microbatch_max_nodes=3, graph_microbatch_max_edges=1,
               monitor_cases=4, patience=9, hard_negatives=2, amp=False)
    cohort, device = TinyCohort(), torch.device("cpu")
    complete, resumed = tmp_path / "complete", tmp_path / "resumed"
    complete.mkdir()
    resumed.mkdir()
    engine.fit(name, "none", cfg, cohort, complete, device, False)
    save = engine.save_checkpoint

    def interrupt(path, record):
        save(path, record)
        if path.name == "latest.pt" and record["epoch"] == 1:
            raise RuntimeError("Simulated interruption")

    monkeypatch.setattr(engine, "save_checkpoint", interrupt)
    with pytest.raises(RuntimeError, match="Simulated interruption"):
        engine.fit(name, "none", cfg, cohort, resumed, device, False)
    monkeypatch.setattr(engine, "save_checkpoint", save)
    engine.fit(name, "none", cfg, cohort, resumed, device, True)
    left, right = [torch.load(p / "latest.pt", weights_only=True) for p in (complete, resumed)]
    assert left["history"] == right["history"]
    assert left["scheduler"] == right["scheduler"]
    assert left["scheduler"]["last_epoch"] == 12
    for key, value in left["state_dict"].items():
        assert torch.equal(value, right["state_dict"][key])
    assert torch.equal(left["torch_rng"], right["torch_rng"])
