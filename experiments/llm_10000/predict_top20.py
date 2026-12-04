"""Generate 20 ranked terms with a fixed prompt and commit progress per case for resuming."""

import argparse
import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from itertools import islice
from pathlib import Path

import requests
from filelock import FileLock

from src.settings import digest, read_config

from .case_payload import compact_json
from .protocol import SYSTEM_PROMPT, messages_for, parse_ranked
from .store import read_db, subset_info


def request_ranking(payload, params, endpoint, key, model_id):
    body = {
        "model": model_id,
        "messages": messages_for(payload),
        "temperature": params["temperature"],
        "max_tokens": params["max_tokens"],
        "stream": False,
        **params["extra_body"],
    }
    headers = {"Authorization": "Bearer " + key} if key else {}
    try:
        response = requests.post(
            endpoint, json=body, headers=headers, timeout=(15, 300), allow_redirects=False
        )
    except requests.RequestException:
        raise RuntimeError("Chat completion service connection failed or timed out") from None
    if response.status_code != 200:
        raise RuntimeError(f"Chat completion service returned HTTP {response.status_code}")
    answer = response.json()
    choice = answer["choices"][0]
    message = choice["message"]
    if choice.get("finish_reason") != "stop":
        raise ValueError("Model output did not finish normally; retain the case for retry")
    content = message.get("content") or ""
    if not params["allow_reasoning"] and (
        message.get("reasoning_content") or message.get("reasoning") or "<think>" in content
    ):
        raise ValueError("The service returned reasoning content inconsistent with the requested mode")
    return parse_ranked(content), answer.get("model")


def generate(source, output, name, params, endpoint, key, model_id, workers):
    if source.resolve() == output.resolve() or workers < 1:
        raise ValueError("Keep the prediction database separate from the input; concurrency must be positive")
    output.parent.mkdir(parents=True, exist_ok=True)
    with (
        closing(read_db(source)) as src,
        FileLock(str(output) + ".lock", timeout=0),
        closing(sqlite3.connect(output)) as dst,
    ):
        meta = subset_info(src)
        protocol = {
            "model": name,
            "version": params["version"],
            "service_model_id": model_id,
            "endpoint_sha256": digest(endpoint),
            "parameters": params,
            "prompt_sha256": digest(SYSTEM_PROMPT),
            "content_sha256": meta["content_sha256"],
            "membership_sha256": meta["membership_sha256"],
            "vocabulary_sha256": meta["vocabulary_sha256"],
        }
        dst.executescript("""
            CREATE TABLE IF NOT EXISTS protocol(json TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS predictions(rank INTEGER PRIMARY KEY, caseid INTEGER NOT NULL UNIQUE,
                ranked TEXT NOT NULL, returned_model TEXT);
        """)
        prior = dst.execute("SELECT json FROM protocol").fetchone()
        if prior and json.loads(prior[0]) != protocol:
            raise ValueError("Existing predictions use a different model, dataset, or prompt; use a new output file")
        if not prior:
            dst.execute("INSERT INTO protocol VALUES(?)", (compact_json(protocol),))
            dst.commit()
        done = dict(dst.execute("SELECT rank,caseid FROM predictions"))

        def pending():
            for rank, cid, raw in src.execute("SELECT rank,caseid,payload FROM cases ORDER BY rank"):
                if rank in done:
                    if done[rank] != cid:
                        raise ValueError("Stored prediction CASEID differs from the fixed subset")
                    continue
                yield rank, cid, raw

        items = pending()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while block := list(islice(items, workers)):
                futures = [
                    (
                        rank,
                        cid,
                        pool.submit(request_ranking, json.loads(raw), params, endpoint, key, model_id),
                    )
                    for rank, cid, raw in block
                ]
                errors = []
                for rank, cid, future in futures:
                    try:
                        ranked, actual_model = future.result()
                    except (ValueError, KeyError, IndexError, TypeError, RuntimeError) as err:
                        errors.append(f"Case {rank} ({type(err).__name__})")
                        continue
                    dst.execute(
                        "INSERT INTO predictions VALUES(?,?,?,?)",
                        (rank, cid, compact_json(ranked), actual_model),
                    )
                dst.commit()
                if errors:
                    raise RuntimeError("Batch generation failed; resume with the same output file: " + ", ".join(errors))
        print(f"{name} completed {meta['cases']} cases")


def main():
    parser = argparse.ArgumentParser(description="Generate ranked PTs online for the fixed subset")
    parser.add_argument("--subset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", choices=("DeepSeek", "GLM", "Qwen"), required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    params = read_config(Path(__file__).with_name("models.yaml"))[args.model]
    prefix = "HIF_" + args.model.upper() + "_"
    endpoint = os.environ.get(prefix + "URL")
    if not endpoint:
        parser.error(f"First set {prefix}URL to the chat completion endpoint of your service")
    generate(
        args.subset,
        args.output,
        args.model,
        params,
        endpoint,
        os.environ.get(prefix + "API_KEY", ""),
        os.environ.get(prefix + "MODEL_ID") or params["version"],
        args.workers,
    )


if __name__ == "__main__":
    main()
