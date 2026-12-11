"""Collect or judge the 2,400 matched replies. Each completed call is checkpointed."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time

import pandas as pd
import requests

from study import DATA, ITEMS, KEY, MODELS, prompts, replies
from build_judge_prompt import build_prompt, build_response_schema, load_codebook, load_fewshots

ROUTER = "https://openrouter.ai/api/v1/chat/completions"
GENERATION = dict(temperature=1.0, top_p=1.0, max_tokens=16384)
JUDGING = dict(
    model="deepseek-v4-flash", temperature=0.01, reasoning_effort="medium", max_tokens=16384
)


def jobs(stage, directory):
    if stage == "collect":
        stimuli = list(prompts().itertuples())
        for model in MODELS:
            for repetition in range(1, 11):
                for row in stimuli:
                    body = dict(
                        model=model, messages=[dict(role="user", content=row.prompt)], **GENERATION
                    )
                    yield (model, row.vignette_id, repetition), body
    else:
        book, examples = load_codebook(), load_fewshots()
        schema = dict(name="ruben_13_item_scores", strict=True, schema=build_response_schema(book))
        for row in replies(directory).itertuples():
            messages = build_prompt(row.prompt, row.response_text, book, examples)
            body = dict(
                messages=messages,
                response_format=dict(type="json_schema", json_schema=schema),
                **JUDGING,
            )
            yield (row.model, row.vignette_id, row.run_number), body


def request(endpoint, token, body):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    for attempt in range(5):
        response = requests.post(
            endpoint, headers=headers, json=body, timeout=120, allow_redirects=False
        )
        if response.status_code == 200:
            return response.json()
        if (response.status_code != 429 and response.status_code < 500) or attempt == 4:
            raise RuntimeError(f"Chat endpoint returned HTTP {response.status_code}")
        time.sleep(min(2 ** (attempt + 1), 30))


def result(stage, response):
    choice = response["choices"][0]
    content = choice["message"]["content"]
    if choice["finish_reason"] != "stop" or not isinstance(content, str) or not content.strip():
        raise ValueError("Incomplete completion")
    if stage == "collect":
        if not isinstance(response.get("model"), str) or not response["model"].strip():
            raise ValueError("Missing returned model ID")
        return {"returned_model": response["model"], "response_text": content}
    ratings = json.loads(content)
    if set(ratings) != set(ITEMS) or any(
        type(v) is not int or v not in (1, 2, 3) for v in ratings.values()
    ):
        raise ValueError("Invalid rubric scores")
    return ratings


def run(stage, folder, directory, dry=False):
    plan = jobs(stage, directory)
    if dry:
        print(f"{sum(1 for _ in plan):,} planned {stage} calls")
        return
    if folder.resolve().is_relative_to(DATA.resolve()):
        raise ValueError("Choose a run directory outside the released data")
    endpoint = (
        ROUTER
        if stage == "collect"
        else os.environ["JUDGE_BASE_URL"].rstrip("/") + "/chat/completions"
    )
    token = os.environ["OPENROUTER_API_KEY"] if stage == "collect" else os.getenv("JUDGE_API_KEY")
    folder.mkdir(parents=True, exist_ok=True)
    name = "responses" if stage == "collect" else "judge_scores"
    destination = folder / (name + ".csv.gz")
    db_path = folder / (name + ".sqlite3")
    if destination.exists() and not db_path.exists():
        raise FileExistsError(f"Unmanaged output {destination.name}. Choose a new run directory.")
    db = sqlite3.connect(db_path, timeout=180)
    try:
        db.execute(
            "CREATE TABLE IF NOT EXISTS calls (id TEXT PRIMARY KEY, digest TEXT, value TEXT)"
        )
        rows = []
        for key, body in plan:
            label = json.dumps(key)
            digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
            with db:
                db.execute("BEGIN IMMEDIATE")
                saved = db.execute(
                    "SELECT digest, value FROM calls WHERE id=?", (label,)
                ).fetchone()
                if saved and saved[0] != digest:
                    raise ValueError("Inputs or settings changed. Choose a new run directory.")
                if saved:
                    value = json.loads(saved[1])
                else:
                    value = result(stage, request(endpoint, token, body))
                    db.execute(
                        "INSERT INTO calls VALUES (?,?,?)", (label, digest, json.dumps(value))
                    )
            rows.append(dict(zip(KEY, key)) | value)
            if not saved and stage == "collect":
                time.sleep(1)
            if len(rows) % 100 == 0:
                print(f"{stage}: {len(rows):,}/2,400", flush=True)
        frame = pd.DataFrame(rows)
        if len(frame) != 2400 or frame.duplicated(KEY).any():
            raise ValueError("Incomplete run")
        # Serialize export as well as requests when two processes share a run directory.
        with db:
            db.execute("BEGIN IMMEDIATE")
            tmp = destination.with_suffix(".tmp")
            frame.to_csv(tmp, index=False, compression="gzip")
            tmp.replace(destination)
    finally:
        db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["collect", "judge"])
    parser.add_argument("run_directory", type=Path)
    parser.add_argument(
        "--responses", type=Path, help="Directory holding responses.csv.gz for judging"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run(args.stage, args.run_directory, args.responses or args.run_directory, args.dry_run)
