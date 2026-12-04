"""Encode case features using unique texts and molecular structures."""

import gc
import os
import sys

from src.encoding.common import atomic_write_json, output_companion_path, read_json, utc_now_text
from src.encoding.encoders import LlamaTextEncoder, MolFormerEncoder, describe_runtime
from src.encoding.pipeline import (
    TARGETS, RunOptions, check_selected_disk_space, discover_years,
    encode_work_item, prepare_signature, resolve_work_items, validate_work_item,
)
from src.encoding.text_indexes import build_text_index, validate_text_index
from src.settings import cohort_parser, data_settings, dataset_paths

COMPACT_TEXT_TARGETS = ("demographic", "regimen")


def build_parser():
    parser = cohort_parser("Encode case features using unique texts and molecular structures")
    parser.add_argument("--target", choices=[*TARGETS, "all"], default="all")
    parser.add_argument("--years", type=int, nargs="+", help="Test years; production unique-text indexes cover all years")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--llama-batch-size", type=int, default=32)
    parser.add_argument("--molformer-batch-size", type=int, default=128)
    parser.add_argument("--csv-chunk-size", type=int, default=10000)
    parser.add_argument("--checkpoint-interval-rows", type=int, default=8192)
    parser.add_argument("--limit", type=int, help="Process only the first N rows and write results to a smoke subdirectory")
    parser.add_argument("--validate-only", action="store_true", help="Validate existing outputs only")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="Verify inputs and resume from a checkpoint")
    mode.add_argument("--overwrite", action="store_true", help="Regenerate selected targets")
    return parser


def _release_encoder(encoder):
    if encoder is not None:
        encoder.model = encoder.tokenizer = None
    gc.collect()
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run(args):
    config = data_settings(args.config)
    inputs = dataset_paths(config, args.cohort)
    for name in ("llama_batch_size", "molformer_batch_size", "csv_chunk_size", "checkpoint_interval_rows", "limit"):
        value = getattr(args, name)
        if value is not None and value < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    targets = list(TARGETS) if args.target == "all" else [args.target]
    compact = [name for name in COMPACT_TEXT_TARGETS if name in targets]
    available = discover_years(inputs) if compact or inputs.quarter else []
    years = list(dict.fromkeys(args.years)) if args.years is not None else available
    if any(y < 1900 or y > 2100 for y in years) or (available and set(years) - set(available)):
        raise ValueError("--years contains invalid years or years outside the selected cohort")
    if compact and args.limit is None and years != available:
        raise ValueError("Production unique-text encoding must cover all discovered years in ascending order")

    output = inputs.work / "embeddings"
    if args.limit is not None:
        output = output / "smoke" / f"limit_{args.limit}"
    results = []
    for name in compact:
        if args.validate_only:
            result = validate_text_index(inputs, output, name, years, args.limit)
        else:
            result = build_text_index(
                inputs, output, name, years, args.limit, args.csv_chunk_size, args.resume, args.overwrite,
            )
        results.append(result)
        print(f"[{result['target']}] {result['status']}, {result['unique_texts']} unique texts", flush=True)

    work_items = resolve_work_items(inputs, targets, years, output)
    options = RunOptions(
        resume=args.resume, overwrite=args.overwrite, limit=args.limit,
        csv_chunk_size=args.csv_chunk_size, batch_size=args.llama_batch_size,
        checkpoint_interval_rows=args.checkpoint_interval_rows,
    )
    if args.limit is None and not args.validate_only:
        check_selected_disk_space(output, work_items, options)
    encoder, active_kind = None, None
    started = utc_now_text()
    run_path = output / "runs" / f"run_{started.replace(':', '').replace('+', '_')}_{os.getpid()}.json"
    error_text = None
    try:
        for work in work_items:
            kind = work.spec.model_kind
            model_dir = config[kind]
            options.batch_size = args.llama_batch_size if kind == "llama" else args.molformer_batch_size
            manifest = output_companion_path(work.output_path, ".manifest.json")
            completed = manifest.is_file() and work.output_path.is_file()
            if args.validate_only or (args.resume and completed):
                saved = read_json(manifest)["signature"]
                dtype = saved["model"]["compute_dtype"]
                if dtype not in {"float16", "bfloat16", "float32"}:
                    raise ValueError(f"Invalid compute dtype in the encoding manifest: {dtype}")
                signature, _ = prepare_signature(work, options, model_dir, dtype, saved["runtime"])
                result = validate_work_item(work, signature)
                if args.resume:
                    result["status"] = "Completed; validated and skipped"
            else:
                _, _, dtype, runtime = describe_runtime(args.device, model_kind=kind)
                signature, rows = prepare_signature(work, options, model_dir, dtype, runtime)
                checkpoint = output_companion_path(work.output_path, ".checkpoint.json")
                publishing = args.resume and checkpoint.is_file() and read_json(checkpoint).get("phase") == "publishing"
                if rows and not publishing:
                    if active_kind != kind:
                        _release_encoder(encoder)
                        encoder = None
                        factory = LlamaTextEncoder if kind == "llama" else MolFormerEncoder
                        encoder = factory(model_dir, args.device, options.batch_size, 512 if kind == "llama" else 202)
                        active_kind = kind
                    if encoder.model_dtype_name != dtype or encoder.runtime_info != runtime:
                        raise RuntimeError("Actual encoder dtype or device differs from the preflight result")
                encode_work_item(work, encoder if rows and not publishing else None, options, signature, rows)
                result = {"target": work.label, "rows": rows, "status": "Encoding completed"}
            results.append(result)
            print(f"[{work.label}] {result['status']}", flush=True)
    except Exception as error:
        error_text = f"{type(error).__name__}: {error}"
        raise
    finally:
        _release_encoder(encoder)
        arguments = {key: str(value) if hasattr(value, "__fspath__") else value for key, value in vars(args).items()}
        arguments.update(root=str(inputs.work), tables=str(inputs.tables), vocab=str(inputs.vocab), years=years)
        atomic_write_json(run_path, {
            "started_at": started, "finished_at": utc_now_text(),
            "status": "failed" if error_text else "success", "error": error_text,
            "arguments": arguments, "results": results,
        })
        print(f"Run manifest: {run_path}", flush=True)
    return 0


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except Exception as error:
        print(f"Encoding failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
