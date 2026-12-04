"""Check case graphs, classification heads, ablations, and temporal ground truth."""

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch

from src.graph.inference import InputCase
from src.metrics import ranking_sums
from src.models.hif_adr import HIFADR


class Vectors:
    def vectors(self, values, molecular=False):
        mapping = {s: i for i, s in enumerate(dict.fromkeys(v for v in values if v is not None))}
        return (
            np.array([mapping.get(v, -1) for v in values], dtype=np.int64),
            np.ones((len(mapping), 768 if molecular else 4096), dtype=np.float16),
        )


def case(role="C"):
    return {
        "case": {
            "demographic": None,
            "medications": [
                {
                    "drug_seq": 2,
                    "drug": "B",
                    "role": role,
                    "regimen": None,
                    "smiles": None,
                    "indications": ["B"],
                },
                {
                    "drug_seq": 1,
                    "drug": "A",
                    "role": "PS",
                    "regimen": "Once daily",
                    "smiles": "CCO",
                    "indications": ["A", "A"],
                },
            ],
        }
    }


@pytest.mark.parametrize("mode,n_drugs,n_indi", [("none", 2, 2), ("no-regimen", 2, 2), ("ps-only", 1, 1)])
def test_graph_and_classifier(mode, n_drugs, n_indi):
    ds = InputCase(case(), Vectors(), mode)
    graph = ds[0]
    nodes, edges = ds.component_counts(np.array([0]))
    assert nodes.tolist() == [graph.num_nodes] and edges.tolist() == [graph.num_edges]
    assert graph["drug"].num_nodes == n_drugs and graph["indication"].num_nodes == n_indi
    assert ("regimen" in graph.node_types) == (mode != "no-regimen")
    assert graph["drug"].smiles_present.tolist() == [True, False][:n_drugs]
    model = HIFADR(
        (ds.node_types, ds.edge_types), 3, {"hidden_dim": 8, "layers": 2, "heads": 2, "dropout": 0}
    )
    assert "scorer.classifier.weight" in model.state_dict()
    logits = model(Batch.from_data_list([graph, graph]))
    assert logits.shape == (2, 3) and torch.isfinite(logits).all()


def test_ps_only_keeps_case_without_ps():
    record = case()
    for med in record["case"]["medications"]:
        med["role"] = "C"
    graph = InputCase(record, Vectors(), "ps-only")[0]
    assert graph["drug"].num_nodes == 0 and graph["case"].num_nodes == 1
    assert graph["case"].x.sum() == 0


def test_unseen_terms_and_unseen_only_cases_count():
    ranked = torch.tensor([[0, 1], [0, 1]])
    truth = torch.tensor([[1, 1], [0, 1]], dtype=torch.bool)
    result = ranking_sums(ranked, truth, torch.tensor([0, -1]), ks=(1, 10))
    assert result["recall@10"] / 2 == 0.25
    assert result["hit@10"] / 2 == 0.5
    assert result["ndcg@10"] / 2 == pytest.approx(0.5 / (1 + 1 / np.log2(3)))
