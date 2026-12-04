"""Build compact case graph indexes stored by year."""

from src.graph.constants import CASE_READOUT
from src.graph.indexing import build_year_index, discover_years
from src.settings import cohort_parser, data_settings, dataset_paths


def main(default_cohort="historical"):
    parser = cohort_parser("Build and verify case graphs")
    parser.set_defaults(cohort=default_cohort)
    parser.add_argument("--chunksize", type=int, default=250000)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.chunksize < 1:
        parser.error("CSV chunk size must be positive")
    inputs = dataset_paths(data_settings(args.config), args.cohort)
    cache = {}
    for year in discover_years(inputs, None):
        status = build_year_index(
            inputs,
            inputs.work / "embeddings",
            inputs.work / "graphs" / CASE_READOUT,
            year,
            chunk_size=args.chunksize,
            validate_only=args.validate_only,
            metadata_cache=cache,
        )
        print(status, flush=True)


if __name__ == "__main__":
    main()
