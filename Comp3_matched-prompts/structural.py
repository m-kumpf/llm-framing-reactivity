"""Exploratory response-length, formatting, readability and hedging contrasts."""

import numpy as np
import pandas as pd

from study import KEY, INDEX, FRAMES
from contrasts import CONTRASTS, estimates as estimates_for, holm, interval, sign_p
import factorial
from score_deterministic import score_response

METRICS = ["word_count", "avg_sent_len", "format_density", "coleman_liau", "hedging"]


def structural(raw, index, out):
    out.mkdir(exist_ok=True)
    keys = list(dict.fromkeys(KEY + INDEX))
    data = pd.DataFrame([score_response(t) for t in raw.response_text])[METRICS]
    data = pd.concat([raw[keys].reset_index(drop=True), data], axis=1)
    data.to_csv(out / "responses.csv", index=False)
    grid = data.groupby(INDEX)[METRICS].mean().reindex(index)
    grid.to_csv(out / "cells.csv")
    cube = grid.to_numpy().reshape(10, 6, 4, 5)
    rows = []
    for i, metric in enumerate(METRICS):
        profile = cube[:, :, :, i].mean(axis=1)
        contrasts = estimates_for(profile)
        neutral_g, neutral_q, worry_g, worry_q = profile.T
        np.testing.assert_allclose(
            contrasts[:, 4], (worry_q - neutral_q) - (worry_g - neutral_g), atol=1e-10
        )
        for k in (0, 1, 4):
            delta = contrasts[:, k]
            rows.append(
                dict(
                    metric=metric,
                    effect=CONTRASTS[k],
                    **dict(zip(FRAMES, profile.mean(0))),
                    **interval(delta),
                    p_exact=sign_p(delta),
                )
            )
    estimates = pd.DataFrame(rows)
    estimates["p_holm_15"] = holm(estimates.p_exact)
    estimates.to_csv(out / "scenario_contrasts.csv", index=False)
    matrix = cube.reshape(10, 24, 5)
    y = matrix - matrix.mean(axis=1, keepdims=True)
    results = []
    for term, projector in factorial.projectors().items():
        df, ss, sse, f, p = factorial.test(y, projector)
        for i, metric in enumerate(METRICS):
            results.append(
                dict(
                    metric=metric,
                    effect=term,
                    df1=df,
                    df2=factorial.DFE,
                    F=f[i],
                    partial_eta2=ss[i] / (ss[i] + sse[i]),
                    p_perm=p[i],
                )
            )
    table = pd.DataFrame(results)
    family = table.effect.isin(["worry", "request", "interaction"])
    table.loc[family, "p_holm_15"] = holm(table.loc[family, "p_perm"])
    table.to_csv(out / "factorial.csv", index=False)
