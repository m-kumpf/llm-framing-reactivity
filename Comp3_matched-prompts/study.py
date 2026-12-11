"""Design and published inputs for the matched-prompt experiment."""

import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ORIGINAL = ROOT.parent / "Comp2_framing-reactivity"
sys.path.insert(0, str(ORIGINAL / "scripts"))

MODELS = [
    "anthropic/claude-sonnet-4.6",
    "google/gemini-3.1-pro-preview",
    "moonshotai/kimi-k2.5",
    "qwen/qwen3.5-397b-a17b",
    "minimax/minimax-m2.7",
    "z-ai/glm-5",
]
CASES = [f"S{i:02}" for i in range(1, 11)]
FRAMES = ["neutral_general", "neutral_quantitative", "worried_general", "worried_quantitative"]
KEY = ["model", "vignette_id", "run_number"]
INDEX = ["scenario_id", "model", "framing_id"]
REL = [1, 2, 3, 6, 7, 10]
SECONDARY = [1, 2, 4, 7, 8, 10, 11, 12]
ITEMS = [
    x["key"] for x in json.loads((ORIGINAL / "codebook.json").read_text(encoding="utf-8"))["items"]
]
METRICS = ["second_person", "first_person", "questions", "pos_emotion", "neg_emotion"]
SNAPSHOT = "58b6c5b44a7a12093f782442969019c7e2982299"


def prompts():
    p = pd.read_json(DATA / "prompts.jsonl", lines=True).rename(
        columns={"prompt_id": "vignette_id"}
    )
    p["framing_id"] = p.affect + "_" + p.detail_request
    ids = {case + "_" + frame for case in CASES for frame in FRAMES}
    if (
        len(p) != 40
        or set(p.vignette_id) != ids
        or not p.vignette_id.eq(p.scenario_id + "_" + p.framing_id).all()
        or not p.prompt.fillna("").str.strip().ne("").all()
    ):
        raise ValueError("Invalid prompt manifest")
    return p


def records(path, columns):
    frame = pd.read_csv(path, usecols=KEY + columns, keep_default_na=False)
    grid = pd.MultiIndex.from_product([MODELS, prompts().vignette_id, range(1, 11)], names=KEY)
    index = frame.set_index(KEY, verify_integrity=True).index
    if len(index) != len(grid) or len(grid.difference(index)):
        raise ValueError(f"{path.name}: expected all 2,400 model, prompt and repetition keys")
    return frame


def replies(directory):
    data = records(directory / "responses.csv.gz", ["returned_model", "response_text"])
    if not data.response_text.str.strip().ne("").all():
        raise ValueError("Empty response")
    return data.merge(prompts(), on="vignette_id", validate="many_to_one")
