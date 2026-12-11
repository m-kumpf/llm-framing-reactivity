"""Restricted permutation tests for the original seven-model study."""

import numpy as np

N_PERM = 10000


def anova(Y):
    """Y: (..., M, F, S). Returns dict with SS, df, F, partial eta2."""
    Y = np.asarray(Y, dtype=float)
    M, F, S = Y.shape[-3:]
    ax = (-3, -2, -1)
    grand = Y.mean(axis=ax, keepdims=True)
    m_mean = Y.mean(axis=(-2, -1), keepdims=True)
    f_mean = Y.mean(axis=(-3, -1), keepdims=True)
    s_mean = Y.mean(axis=(-3, -2), keepdims=True)
    mf_mean = Y.mean(axis=-1, keepdims=True)
    ss = {
        "model": F * S * ((m_mean - grand) ** 2).sum(axis=ax),
        "framing": M * S * ((f_mean - grand) ** 2).sum(axis=ax),
        "scenario": M * F * ((s_mean - grand) ** 2).sum(axis=ax),
        "interaction": S * ((mf_mean - m_mean - f_mean + grand) ** 2).sum(axis=ax),
        "total": ((Y - grand) ** 2).sum(axis=ax),
    }
    ss["resid"] = ss["total"] - ss["model"] - ss["framing"] - ss["scenario"] - ss["interaction"]
    df = {"model": M - 1, "framing": F - 1, "scenario": S - 1, "interaction": (M - 1) * (F - 1)}
    df["resid"] = M * F * S - 1 - sum(df.values())
    out = {"ss": ss, "df": df}
    for eff in ("model", "framing", "interaction"):
        if df[eff] == 0:
            continue
        out[f"F_{eff}"] = (ss[eff] / df[eff]) / (ss["resid"] / df["resid"])
        out[f"eta2_{eff}"] = ss[eff] / (ss[eff] + ss["resid"])
    return out


def perm_tests(Y, rng, n_perm=N_PERM):
    """Permutation p-values, same scheme as the published analysis."""
    M, F, S = Y.shape
    obs = anova(Y[None])
    res = {}
    batch = np.broadcast_to(Y, (n_perm,) + Y.shape).copy()
    null = anova(rng.permuted(batch, axis=2))["F_framing"]
    res["framing"] = (1 + np.sum(null >= obs["F_framing"][0])) / (1 + n_perm)
    if M > 1:
        batch = np.broadcast_to(Y, (n_perm,) + Y.shape).copy()
        null = anova(rng.permuted(batch, axis=1))["F_model"]
        res["model"] = (1 + np.sum(null >= obs["F_model"][0])) / (1 + n_perm)
        grand = Y.mean()
        fitted = (
            Y.mean(axis=(1, 2), keepdims=True)
            + Y.mean(axis=(0, 2), keepdims=True)
            + Y.mean(axis=(0, 1), keepdims=True)
            - 2 * grand
        )
        resid = Y - fitted
        flat = np.broadcast_to(resid.reshape(M * F, S), (n_perm, M * F, S)).copy()
        rperm = rng.permuted(flat, axis=1).reshape(n_perm, M, F, S)
        null = anova(fitted[None] + rperm)["F_interaction"]
        res["interaction"] = (1 + np.sum(null >= obs["F_interaction"][0])) / (1 + n_perm)
    stats = {}
    for eff in res:
        stats[eff] = {
            "F": float(obs[f"F_{eff}"][0]),
            "eta2p": float(obs[f"eta2_{eff}"][0]),
            "p_perm": float(res[eff]),
            "df1": obs["df"][eff],
            "df2": obs["df"]["resid"],
        }
    stats["_ss"] = {k: float(v[0]) for k, v in obs["ss"].items()}
    return stats


def cell_array(df, col, models, framings, scenarios):
    piv = (
        df.groupby(["model", "framing_id", "scenario_id"])[col]
        .mean()
        .unstack("scenario_id")
        .reindex(columns=scenarios)
    )
    arr = np.empty((len(models), len(framings), len(scenarios)))
    for i, m in enumerate(models):
        for j, f in enumerate(framings):
            arr[i, j] = piv.loc[(m, f)].to_numpy()
    assert not np.isnan(arr).any()
    return arr
