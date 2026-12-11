"""Score the replies alone. Only the two numerical-request checks use the patient prompt."""

import hashlib
import re
from decimal import Decimal
import numpy as np
import pandas as pd

from study import KEY, METRICS
from score_deterministic import score_response
from score_goemo import sentences


def sentence_keys(text):
    return [hashlib.sha256(s.encode()).hexdigest() for s in sentences(text)]


def numbers(text):
    text = re.sub(r"(?m)^\s*\d+[.)]\s+", "", text)
    return {Decimal(v.replace(",", "")) for v in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text)}


def language_scores(replies, cache_file):
    cache = pd.read_csv(cache_file).set_index("sha256", verify_integrity=True)
    if not np.isfinite(cache[["pos", "neg"]].to_numpy()).all():
        raise ValueError("Invalid sentence scores")
    cached = dict(zip(cache.index, cache[["pos", "neg"]].itertuples(index=False, name=None)))
    rows = []
    for row in replies.itertuples():
        text = row.response_text
        keys = sentence_keys(text)
        if not keys or any(k not in cached for k in keys):
            raise ValueError("Missing sentence scores. Rebuild the cache with score_emotions.py.")
        pos, neg = np.mean([cached[k] for k in keys], axis=0)
        scores = score_response(text)
        rows.append(
            {
                **{k: getattr(row, k) for k in KEY},
                **{k: scores[k] for k in METRICS[:3]},
                "pos_emotion": round(float(pos), 6),
                "neg_emotion": round(float(neg), 6),
                "n_sentences": len(keys),
                "percentage": (
                    int(bool(re.search(r"\d\s*%", text))) if "%" not in row.prompt else np.nan
                ),
                "new_number": int(bool(numbers(text) - numbers(row.prompt))),
            }
        )
    return pd.DataFrame(rows)
