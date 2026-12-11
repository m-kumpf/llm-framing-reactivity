"""Rebuild the sentence score cache from the pinned GoEmotions model on CPU."""

import argparse
import hashlib
import os
from pathlib import Path
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from study import DATA, SNAPSHOT, replies
from score_goemo import ALL_28_LABELS, NEGATIVE_LABELS, POSITIVE_LABELS, sentences


def score(texts, offline=False):
    model_id = "SamLowe/roberta-base-go_emotions"
    options = dict(revision=SNAPSHOT, local_files_only=offline)
    tokenizer = AutoTokenizer.from_pretrained(model_id, **options)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, **options).eval()
    labels = model.config.id2label
    if (
        set(labels.values()) != set(ALL_28_LABELS)
        or model.config.problem_type != "multi_label_classification"
    ):
        raise ValueError("Unexpected classifier labels or activation")
    positive = [i for i, label in labels.items() if label in POSITIVE_LABELS]
    negative = [i for i, label in labels.items() if label in NEGATIVE_LABELS]
    unique = {hashlib.sha256(s.encode()).hexdigest(): s for text in texts for s in sentences(text)}
    keys = sorted(unique, key=lambda k: (len(unique[k]), k))
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    with torch.inference_mode():
        for start in range(0, len(keys), 64):
            batch = keys[start : start + 64]
            tokens = tokenizer(
                [unique[k] for k in batch], padding=True, truncation=True, return_tensors="pt"
            )
            probs = model(**tokens).logits.sigmoid().double().numpy()
            for key, p in zip(batch, probs):
                yield key, p[positive].sum(), p[negative].sum()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, required=True, help="New .csv.gz file")
    parser.add_argument("--offline", action="store_true", help="Use locally cached weights")
    args = parser.parse_args()
    if args.output.exists() or not args.output.name.endswith(".csv.gz"):
        parser.error("--output must be a new .csv.gz file")
    scores = pd.DataFrame(
        score(replies(args.data).response_text, args.offline), columns=["sha256", "pos", "neg"]
    )
    scores.to_csv(args.output, index=False)
