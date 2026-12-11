"""Paired scenario contrasts, interval estimates and sensitivity analyses."""

import itertools
import numpy as np
import pandas as pd
from scipy.stats import t

from study import CASES, FRAMES, INDEX, KEY, METRICS, MODELS

CONTRASTS = ["worry", "request", "worry_general", "worry_quantitative", "interaction"]
WEIGHTS = np.array(
    [[-0.5, -0.5, 0.5, 0.5], [-0.5, 0.5, -0.5, 0.5], [-1, 0, 1, 0], [0, -1, 0, 1], [1, -1, -1, 1]]
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def cube(data, name):
    return data[name].to_numpy().reshape(10, 6, 4)


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def sign_p(x):
    signs = np.array(list(itertools.product((-1, 1), repeat=len(x))))
    return np.mean(abs((signs * x).sum(axis=1)) >= abs(np.sum(x)) - 1e-10)


def save(out, frame, name):
    frame.to_csv(out / name, index=False)


def interval(x):
    n = len(x)
    margin = t.ppf(0.975, n - 1) * np.std(x, ddof=1) / np.sqrt(n)
    return dict(
        n_cases=n, estimate=np.mean(x), lower=np.mean(x) - margin, upper=np.mean(x) + margin
    )


def estimates(y):
    return np.einsum("...j,kj->...k", y, WEIGHTS)


def paired(data, out):
    y = cube(data, "relationship")
    contrasts = estimates(y)
    cases = contrasts.mean(axis=1)
    results = []
    for i, name in enumerate(CONTRASTS):
        x = cases[:, i]
        results.append(
            dict(
                contrast=name,
                **interval(x),
                p_exact=sign_p(x),
                positive_cases=int((x > 1e-10).sum()),
            )
        )
    tests = pd.DataFrame(results)
    tests["p_holm_5"] = holm(tests.p_exact)
    save(out, tests, "primary_contrasts.csv")
    frame = pd.DataFrame(contrasts.reshape(60, 5), columns=CONTRASTS)
    frame.insert(0, "model", MODELS * 10)
    frame.insert(0, "scenario_id", np.repeat(CASES, 6))
    save(out, frame, "model_scenario_contrasts.csv")
    save(
        out,
        pd.DataFrame(cases, columns=CONTRASTS).assign(scenario_id=CASES),
        "scenario_contrasts.csv",
    )
    by_model = []
    for i, m in enumerate(MODELS):
        for j, c in enumerate(CONTRASTS):
            by_model.append(dict(model=m, contrast=c, **interval(contrasts[:, i, j])))
    save(out, pd.DataFrame(by_model), "model_contrasts.csv")
    save(
        out,
        pd.DataFrame(
            [dict(condition=f, **interval(y[:, :, i].mean(axis=1))) for i, f in enumerate(FRAMES)]
        ),
        "condition_means.csv",
    )
    return tests


def language(data, scores, cell_index, out):
    merged = data.merge(scores, on=KEY, how="outer", validate="1:1", indicator=True)
    require(merged._merge.eq("both").all(), "Language key mismatch")
    require(
        (merged.percentage.isna() == merged.scenario_id.eq("S01")).all(),
        "Percentage sample changed",
    )
    names = METRICS + ["percentage", "new_number"]
    table = merged.groupby(INDEX)[names].mean().reindex(cell_index)
    save(out, table.reset_index(), "language_cell_means.csv")
    rows = []
    for name in names:
        values = cube(table, name)
        if name == "percentage":
            values = values[1:]
        require(np.isfinite(values).all(), f"Incomplete {name}")
        avg = values.mean(axis=1)
        stats = estimates(avg)
        for i, effect in enumerate(CONTRASTS):
            rows.append(
                dict(
                    metric=name,
                    contrast=effect,
                    **dict(zip(FRAMES, avg.mean(axis=0))),
                    **interval(stats[:, i]),
                )
            )
    save(out, pd.DataFrame(rows), "language_contrasts.csv")
    freq = merged.groupby(["affect", "detail_request"])[["percentage", "new_number"]].agg(
        ["sum", "count", "mean"]
    )
    freq.columns = ["_".join(c) for c in freq.columns]
    save(out, freq.reset_index(), "number_check.csv")
    return pd.DataFrame(rows)


def summarize(y, variant, excluded=""):
    contrasts = (y * WEIGHTS[0]).sum(axis=2)
    by_case = contrasts.mean(axis=1)
    n = len(by_case)
    effect = by_case.mean()
    margin = t.ppf(0.975, n - 1) * by_case.std(ddof=1) / np.sqrt(n)
    matched = y[:, :, 2:] - y[:, :, :2]
    return dict(
        variant=variant,
        excluded=excluded,
        n_cases=n,
        n_models=y.shape[1],
        estimate=effect,
        lower=effect - margin,
        upper=effect + margin,
        positive_pairs=int((matched > 1e-10).sum()),
        total_pairs=matched.size,
    )


def sensitivity(data):
    y = cube(data, "relationship")
    results = [summarize(cube(data, name), name) for name in ["relationship", "omit_6", "omit_1"]]
    for axis, labels, variant in [(0, CASES, "omit_scenario"), (1, MODELS, "omit_model")]:
        for i, label in enumerate(labels):
            results.append(summarize(np.delete(y, i, axis=axis), variant, label))
    return pd.DataFrame(results)
