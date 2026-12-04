"""Train non-graph MLP, Transformer, GAT, and RGCN baselines."""

from src.training.cli import training_main

if __name__ == "__main__":
    training_main(baseline=True)
