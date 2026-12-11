"""Scenario-blocked factorial tests with Freedman–Lane permutations."""

import numpy as np
import pandas as pd

from study import SECONDARY
from contrasts import CONTRASTS, WEIGHTS, cube, holm, sign_p

SEED = 42
DRAWS = 10000
DFE = 207


def projectors():
    mean_model = np.ones((6, 6)) / 6
    diff_model = np.eye(6) - mean_model
    proj = {"model": np.kron(diff_model, np.ones((4, 4)) / 4)}
    for i in (0, 1, 4):
        direction = WEIGHTS[i]
        p = np.outer(direction, direction) / (np.sum(direction**2))
        proj[CONTRASTS[i]] = np.kron(mean_model, p)
        proj["model_" + CONTRASTS[i]] = np.kron(diff_model, p)
    np.testing.assert_allclose(sum(proj.values()), np.eye(24) - 1 / 24, atol=1e-12)
    return proj


def test(y, projector):
    df = int(round(np.trace(projector)))
    mean = y.mean(axis=0)
    fit = np.einsum("ij,je->ie", projector, mean)
    ss = 10 * np.square(fit).sum(axis=0)
    residual = y - mean
    sse = np.square(residual).sum(axis=(0, 1))
    observed = ss * DFE / (df * sse)
    reduced_resid = residual + fit
    # The reduced fitted values vanish under both the effect and residual
    # projections. Within-case permutations preserve the residual energy.
    energy = np.square(reduced_resid).sum(axis=(0, 1))
    exceed = np.zeros(y.shape[-1], dtype=int)
    rng = np.random.default_rng(SEED)
    for start in range(0, DRAWS, 100):
        batch = min(100, DRAWS - start)
        order = rng.permuted(np.broadcast_to(np.arange(24), (batch, 10, 24)), axis=2)
        moved = reduced_resid[np.arange(10)[:, None], order]
        means = moved.mean(axis=1)
        null_ss = 10 * np.square(np.einsum("ij,bje->bie", projector, means)).sum(axis=1)
        null_sse = energy - 10 * np.square(means).sum(axis=1)
        null_f = null_ss * DFE / (df * null_sse)
        exceed += (null_f >= observed - 1e-10).sum(axis=0)
    return df, ss, sse, observed, (exceed + 1) / (DRAWS + 1)


def factorial(data):
    items = sorted(k for k in data if k.startswith("item_"))
    endpoints = ["relationship"] + [items[i - 1] for i in SECONDARY]
    matrix = np.stack([cube(data, name).reshape(10, 24) for name in endpoints], axis=-1)
    y = matrix - matrix.mean(axis=1, keepdims=True)
    project = projectors()
    terms = []
    for effect, proj in project.items():
        df, ss, sse, f, p = test(y, proj)
        for i, name in enumerate(endpoints):
            terms.append(
                dict(
                    endpoint=name,
                    effect=effect,
                    df1=df,
                    df2=DFE,
                    ss=ss[i],
                    residual_ss=sse[i],
                    F=f[i],
                    partial_eta2=ss[i] / (ss[i] + sse[i]),
                    p_perm=p[i],
                    draws=DRAWS,
                    seed=SEED,
                )
            )
    table = pd.DataFrame(terms)
    family = table.endpoint.ne("relationship") & table.effect.isin(
        ["worry", "request", "interaction"]
    )
    table.loc[family, "p_holm_24"] = holm(table.loc[family, "p_perm"])
    for idx, row in table[family].iterrows():
        weight = WEIGHTS[CONTRASTS.index(row.effect)]
        deltas = (cube(data, row.endpoint).mean(axis=1) * weight).sum(axis=1)
        table.loc[idx, "mean_difference"] = deltas.mean()
        table.loc[idx, "scenario_p"] = sign_p(deltas)
    table.loc[family, "scenario_holm_24"] = holm(table.loc[family, "scenario_p"])
    return table
