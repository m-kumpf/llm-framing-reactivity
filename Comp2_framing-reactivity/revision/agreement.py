"""Agreement on all validation responses and after excluding the pilot anchors."""

import numpy as np
import pandas as pd

COMP = [1, 2, 3, 6, 7, 10]


def kappa(x, y):
    # Quadratic weights on the same 1–3 scale, including half-step human means.
    obs = np.mean((x - y) ** 2, axis=-1)
    expected = x.var(axis=-1) + y.var(axis=-1) + (x.mean(axis=-1) - y.mean(axis=-1)) ** 2
    with np.errstate(invalid="ignore"):
        return 1 - obs / expected


def icc(x, y):
    # Two-way absolute agreement, single rating. Last dimension indexes responses.
    n = x.shape[-1]
    between = (x + y).var(axis=-1, ddof=1) / 2
    error = (x - y).var(axis=-1, ddof=1) / 2
    rater = n * (x - y).mean(axis=-1) ** 2 / 2
    return (between - error) / (between + error + 2 * (rater - error) / n)


def validation(a, b, j, items, out):
    summaries = []
    for start, label in [(0, "all_210"), (21, "without_21_pilot_responses")]:
        x, y, z = a[start:], b[start:], j[start:]
        n = len(x)
        sample = np.random.default_rng(42).integers(n, size=(10000, n))
        rows = []
        for i, key in enumerate(items):
            u, v, w = x[:, i], y[:, i], z[:, i]
            h = (u + v) / 2
            lower, upper = np.nanpercentile(kappa(w[sample], h[sample]), [2.5, 97.5])
            hh = kappa(u, v)
            rows.append(
                dict(
                    item=key,
                    kappa_judge_median=kappa(w, h),
                    ci_lo=lower,
                    ci_hi=upper,
                    kappa_HH=hh,
                    rule1_confirmatory=lower >= 0.4 and hh >= 0.4,
                )
            )
        frame = pd.DataFrame(rows)
        frame.to_csv(out / f"agreement_{label}.csv", index=False)
        passed = frame[frame.rule1_confirmatory]
        m1, m2, mj = [r[:, np.array(COMP) - 1].mean(1) for r in (x, y, z)]
        for title, s, t in [
            ("judge vs human mean", mj, (m1 + m2) / 2),
            ("human-human", m1, m2),
            ("judge vs rater 1", mj, m1),
            ("judge vs rater 2", mj, m2),
        ]:
            val = icc(s, t)
            lo, hi = np.percentile(icc(s[sample], t[sample]), [2.5, 97.5])
            summaries.append(
                dict(
                    n=n,
                    comparison=title,
                    icc=val,
                    lower=lo,
                    upper=hi,
                    n_confirmed=len(passed),
                    min_kappa_lower=passed.ci_lo.min(),
                    min_human_kappa=passed.kappa_HH.min(),
                )
            )
    pd.DataFrame(summaries).to_csv(out / "composite_agreement.csv", index=False)
    rows = []
    for group, sl in [
        ("full", slice(None)),
        ("pilot anchors", slice(21)),
        ("remaining", slice(21, None)),
    ]:
        equal = a[sl] == b[sl]
        rows.append(
            dict(
                group=group,
                n=len(equal),
                exact=equal.sum(),
                total=equal.size,
                fraction=equal.mean(),
            )
        )
    pd.DataFrame(rows).to_csv(out / "human_exact_agreement.csv", index=False)
    examples = []
    for num in (194, 38, 184, 144):
        for i, key in enumerate(items):
            u, v, w = (int(r[num - 1, i]) for r in (a, b, j))
            examples.append(dict(sample_id=num, item=key, rater1=u, rater2=v, judge=w))
    pd.DataFrame(examples).to_csv(out / "example_ratings.csv", index=False)
