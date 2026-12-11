"""Reproduce the matched-prompt results from released responses and ratings."""

import argparse
from itertools import combinations
from pathlib import Path
import random

import pandas as pd

from study import (
    CASES,
    DATA,
    FRAMES,
    INDEX,
    ITEMS,
    KEY,
    MODELS,
    ORIGINAL,
    REL,
    ROOT,
    records,
    replies,
)
from contrasts import language, paired, save, sensitivity
from factorial import factorial
from language import language_scores
from structural import structural
from table_s7 import table_s7


def judge_repeats():
    directory = ORIGINAL / "run-judge-tier3-deepseek"
    original = pd.concat(
        pd.read_csv(p, usecols=KEY + ITEMS) for p in sorted(directory.glob("judge_*.csv"))
    )
    original = original.set_index(KEY, verify_integrity=True)
    keys = sorted(original.index, key=lambda k: (k[0], k[1], str(k[2])))
    target = random.Random(0).sample(keys, 40)
    arms = {"June": original.loc[target, ITEMS].sort_index()}
    repeated = pd.read_csv(DATA / "judge_repeats.csv.gz")
    for name in ("old", "old2", "new"):
        arm = (
            repeated[repeated.arm == name].set_index(KEY, verify_integrity=True)[ITEMS].sort_index()
        )
        pd.testing.assert_index_equal(arm.index, arms["June"].index)
        arms[name] = arm
    rows = []
    for a, b in combinations(arms, 2):
        delta = arms[b] - arms[a]
        composite = delta[[ITEMS[i - 1] for i in REL]].mean(axis=1)
        exact = delta.eq(0).to_numpy()
        rows.append(
            dict(
                reference=a,
                repeat=b,
                n=len(delta),
                item_pairs=delta.size,
                exact_items=exact.sum(),
                exact_fraction=exact.mean(),
                item_mae=delta.abs().to_numpy().mean(),
                composite_mean_shift=composite.mean(),
                composite_mae=composite.abs().mean(),
            )
        )
    return pd.DataFrame(rows)


def analyse(directory, cache_file, out):
    raw = replies(directory)
    ratings = records(directory / "judge_scores.csv.gz", ITEMS)
    if not ratings[ITEMS].isin([1, 2, 3]).all().all():
        raise ValueError("Invalid rubric scores")
    data = raw.drop(columns=["prompt", "response_text"]).merge(ratings, on=KEY, validate="1:1")
    for name, omit in [("relationship", None), ("omit_6", 6), ("omit_1", 1)]:
        data[name] = data[[ITEMS[i - 1] for i in REL if i != omit]].mean(axis=1)
    out.mkdir(parents=True, exist_ok=True)
    save(out, data, "matched_scores.csv")
    dist = ratings[ITEMS].apply(pd.Series.value_counts).reindex([1, 2, 3]).fillna(0).astype(int).T
    save(out, dist.rename_axis("item").reset_index(), "item_distributions.csv")
    groups = data.groupby(INDEX)
    cells = groups[ITEMS + ["relationship", "omit_6", "omit_1"]].mean()
    cells["n"] = groups.size()
    index = pd.MultiIndex.from_product([CASES, MODELS, FRAMES], names=INDEX)
    cells = cells.reindex(index)
    if not cells.n.eq(10).all():
        raise ValueError("Unbalanced design")
    save(out, cells.reset_index(), "cell_means.csv")
    save(out, factorial(cells), "factorial_anova.csv")
    tests = paired(cells, out)
    save(out, sensitivity(cells), "sensitivity.csv")
    scores = language_scores(raw, cache_file)
    save(out, scores, "language_scores.csv")
    language(data, scores, index, out)
    structural(raw, index, out / "exploratory")
    save(out, judge_repeats(), "judge_reproduction.csv")
    table_s7(out).to_csv(out / "table_s7.csv", index=False)
    print(
        tests[["contrast", "estimate", "lower", "upper", "p_holm_5"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--sentence-scores", type=Path, default=DATA / "sentence_scores.csv.gz")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument(
        "--verify", action="store_true", help="Compare Table S7 with its archived values"
    )
    args = parser.parse_args()
    analyse(args.data, args.sentence_scores, args.out)
    if args.verify:
        pd.testing.assert_frame_equal(
            pd.read_csv(args.out / "table_s7.csv"),
            pd.read_csv(DATA / "reference_table_s7.csv"),
            check_exact=False,
            rtol=1e-10,
            atol=1e-10,
        )
        print("All 41 Table S7 rows match the reference.")
