from typing import Dict, Tuple

GRAPH_SCHEMA_VERSION = 4
CASE_READOUT = "case_readout"
BUILD_TOPOLOGIES = (CASE_READOUT,)

ROLES: Tuple[str, ...] = ("ps", "ss", "i", "c")
ROLE_TO_ID: Dict[str, int] = {
    "PS": 0,
    "SS": 1,
    "I": 2,
    "C": 3,
}

CASE_FEATURE_COLUMNS: Tuple[str, ...] = (
    "ps_count",
    "ss_count",
    "i_count",
    "c_count",
    "regimen_present_count",
    "indication_count",
)

INDEX_ARRAY_SPECS = {
    "primaryid": "int64",
    "caseid": "int64",
    "case_features": "float32",
    "demographic_id": "int32",
    "drug_ptr": "int64",
    "drug_seq": "int64",
    "drug_text_id": "int64",
    "smiles_id": "int64",
    "role_id": "uint8",
    "regimen_id": "int32",
    "regimen_present": "bool",
    "indication_ptr": "int64",
    "indication_id": "int64",
    "drug_indication_ptr": "int64",
    "drug_indication_src": "int64",
    "drug_indication_dst": "int64",
    "label_ptr": "int64",
    "label_pt_id": "int64",
}


def case_edge_types(remove_regimen: bool = False) -> Tuple[Tuple[str, str, str], ...]:
    edges = [
        ("case", "has_demo", "demographic"),
        ("demographic", "demo_of", "case"),
    ]
    for role in ROLES:
        if remove_regimen:
            edges.append(("case", "has_drug_%s" % role, "drug"))
            edges.append(("drug", "drug_%s_of" % role, "case"))
        else:
            edges.append(("case", "has_regimen_%s" % role, "regimen"))
            edges.append(("regimen", "regimen_%s_of" % role, "case"))
    edges.extend(
        [
            ("case", "has_indi", "indication"),
            ("indication", "indi_of", "case"),
            ("drug", "administered_as", "regimen"),
            ("regimen", "regimen_of", "drug"),
            ("drug", "indicated_for", "indication"),
            ("indication", "treated_with", "drug"),
        ]
    )
    if remove_regimen:
        edges = [edge for edge in edges if "regimen" not in (edge[0], edge[2])]
    return tuple(edges)
