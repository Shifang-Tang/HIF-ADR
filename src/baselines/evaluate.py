"""Evaluate frozen learning-based baselines."""

from src.training.cli import evaluation_main

if __name__ == "__main__":
    evaluation_main(baseline=True)
