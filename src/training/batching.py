"""Preserve the original annual block order and complete-graph microbatch boundaries."""

import numpy as np
import torch


def annual_batches(rows, offsets, batch_size, block_size, seed, epoch):
    """Shuffle annual blocks with a private generator; epoch is zero-based."""
    if batch_size <= 0 or block_size < batch_size:
        raise ValueError("Batch size must be positive and no larger than the shuffle block")
    bounds = np.searchsorted(rows, offsets)
    blocks = [
        (start, min(start + block_size, stop))
        for begin, stop in zip(bounds[:-1], bounds[1:])
        for start in range(begin, stop, block_size)
    ]
    generator = torch.Generator().manual_seed(int(seed) + int(epoch))
    order = torch.randperm(len(blocks), generator=generator).tolist()
    return [
        rows[start : min(start + batch_size, stop)]
        for index in order
        for begin, stop in [blocks[index]]
        for start in range(begin, stop, batch_size)
    ]


def graph_slices(nodes, edges, max_nodes, max_edges):
    """Greedily pack complete cases in order, retaining an oversized case on its own."""
    if max_nodes <= 0 or max_edges <= 0:
        raise ValueError("Graph node and edge budgets must be positive")
    if len(nodes) != len(edges) or np.any(nodes < 0) or np.any(edges < 0):
        raise ValueError("Graph component counts must match and be nonnegative")
    begin = node_sum = edge_sum = 0
    for index, (node_count, edge_count) in enumerate(zip(nodes, edges)):
        if index > begin and (node_sum + node_count > max_nodes or edge_sum + edge_count > max_edges):
            yield slice(begin, index)
            begin, node_sum, edge_sum = index, 0, 0
        node_sum += int(node_count)
        edge_sum += int(edge_count)
    if len(nodes):
        yield slice(begin, len(nodes))
