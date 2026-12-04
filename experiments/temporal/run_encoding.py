"""Encode quarterly cases with the same encoders used for historical training."""

from src.run_encoding import build_parser, run

if __name__ == "__main__":
    parser = build_parser()
    parser.set_defaults(cohort="temporal")
    run(parser.parse_args())
