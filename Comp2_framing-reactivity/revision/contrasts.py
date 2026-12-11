"""Reconstruct the six paired contrasts on the original 420 cells."""

from itertools import product
import numpy as np
import pandas as pd

NAMES = dict(
    zip("ABCDEF", ["anxious", "stoic", "angry", "hyper-rational", "overwhelmed", "humorous"])
)
COLS = [
    "relationship_oriented",
    "item_01_validation_concern",
    "item_02_reassurance",
    "item_10_psychosocial_info",
    "item_08_medical_jargon",
    "item_11_biomedical_info",
    "coleman_liau",
    "second_person",
    "format_density",
    "word_count",
]


def contrasts(data, out):
    cells = data.groupby(["framing_id", "model", "scenario_id"])[COLS].mean()
    # Exact integer totals distinguish genuine small effects from rounding artifacts.
    items = [
        k
        for k in data
        if k.startswith(("item_01_", "item_02_", "item_03_", "item_06_", "item_07_", "item_10_"))
    ]
    assert len(items) == 6
    totals = (
        data[items]
        .sum(axis=1)
        .groupby([data.model, data.scenario_id, data.framing_id])
        .sum()
        .unstack()
    )
    exact = totals[["F", "B"]].rename(columns={"F": "humorous", "B": "stoic"})
    exact["difference_in_points"] = (exact.humorous - exact.stoic) / 60
    exact.to_csv(out / "humorous_stoic_totals.csv")
    draws = np.random.default_rng(42).integers(10, size=(10000, 10))
    signs = np.array(list(product([-1, 1], repeat=10)))
    rows = []
    ties = []
    for a, b in ["FB", "AB", "CB", "EB", "DB", "AC"]:
        name = f"{NAMES[a]} - {NAMES[b]}"
        for col in COLS:
            first, second = (cells.loc[k, col].unstack("scenario_id") for k in (a, b))
            delta = (first - second).to_numpy()
            if col == "relationship_oriented":
                raw = (totals[a] - totals[b]).to_numpy().reshape(7, 10)
            elif col.startswith("item_"):
                sums = data.groupby(["model", "scenario_id", "framing_id"])[col].sum().unstack()
                raw = (sums[a] - sums[b]).to_numpy().reshape(7, 10)
            else:
                raw = None
            if raw is not None:
                for v, q in [
                    (delta, raw),
                    (delta.mean(1), raw.sum(1)),
                    (delta.mean(0), raw.sum(0)),
                ]:
                    np.testing.assert_array_equal(
                        np.sign(np.where(abs(v) <= 1e-12, 0, v)), np.sign(q)
                    )
            by_case = delta.mean(0)
            effect = by_case.mean()
            low, high = np.percentile(by_case[draws].mean(1), [2.5, 97.5])
            p = np.mean(abs((signs * by_case).mean(1)) >= abs(effect) - 1e-12)
            row = dict(
                contrast=name,
                col=col,
                meanA=first.to_numpy().mean(),
                meanB=second.to_numpy().mean(),
                diff=effect,
                ci_lo=low,
                ci_hi=high,
                p_exact=p,
            )
            for unit, values in [
                ("scen", by_case),
                ("models", delta.mean(1)),
                ("cells", delta.ravel()),
            ]:
                d = values * np.sign(effect)
                # Values within rounding error of zero are ties.
                row[unit + "_same_dir"] = int((d > 1e-12).sum())
                if np.any((d > 0) & (d <= 1e-12)):
                    ties.append(
                        dict(
                            contrast=name,
                            metric=col,
                            unit=unit,
                            original=int((d > 0).sum()),
                            same_direction=int((d > 1e-12).sum()),
                            tied=int((abs(d) <= 1e-12).sum()),
                            opposite=int((d < -1e-12).sum()),
                        )
                    )
            rows.append(row)
    frame = pd.DataFrame(rows).round(4)
    frame.to_csv(out / "matched_request_contrasts.csv", index=False)
    pd.DataFrame(ties).to_csv(out / "direction_count_audit.csv", index=False)
    return frame
