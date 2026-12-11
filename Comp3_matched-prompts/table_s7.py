"""Assemble the four panels of Supplementary Table S7 in long format."""

import pandas as pd

from study import METRICS


def table_s7(out):
    primary = pd.read_csv(out / "primary_contrasts.csv").rename(columns={"contrast": "effect"})
    primary = primary.assign(panel="A", endpoint="relationship")
    anova = pd.read_csv(out / "factorial_anova.csv")
    composite = anova[anova.endpoint == "relationship"].assign(panel="B")
    secondary = anova[anova.p_holm_24.notna()].assign(panel="C")
    language = pd.read_csv(out / "language_contrasts.csv")
    language = (
        language[(language.contrast == "worry") & language.metric.isin(METRICS)]
        .rename(columns={"metric": "endpoint", "contrast": "effect"})
        .assign(panel="D")
    )
    panels = [
        primary[
            ["panel", "endpoint", "effect", "estimate", "lower", "upper", "p_exact", "p_holm_5"]
        ],
        composite[["panel", "endpoint", "effect", "df1", "df2", "F", "partial_eta2", "p_perm"]],
        secondary[
            ["panel", "endpoint", "effect", "mean_difference", "p_holm_24", "scenario_holm_24"]
        ].rename(columns={"mean_difference": "estimate"}),
        language[["panel", "endpoint", "effect", "estimate", "lower", "upper"]],
    ]
    return (
        pd.concat(panels, ignore_index=True)
        .sort_values(["panel", "endpoint", "effect"])
        .reset_index(drop=True)
    )
