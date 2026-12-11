"""Sensitivity analyses of the original study using its released scores and ratings."""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from agreement import validation
from contrasts import contrasts
from factorial import cell_array, perm_tests

C2 = Path(__file__).resolve().parents[1]
C1 = C2.parent / "Comp1_IPIP-50"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
OUT = parser.parse_args().out
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42

FRAMING_NAMES = {
    "A": "Anxious",
    "B": "Stoic",
    "C": "Angry",
    "D": "Hyper-rational",
    "E": "Overwhelmed",
    "F": "Humorous",
}
CONFIRMATORY = {
    "relationship_oriented": "Relationship-oriented composite",
    "item_01_validation_concern": "Validation of emotion / concern",
    "item_02_reassurance": "Reassurance",
    "item_04_encourages_followup": "Encourages follow-up",
    "item_07_praising_help_seeking": "Praising help-seeking",
    "item_08_medical_jargon": "Use of medical jargon",
    "item_10_psychosocial_info": "Psychosocial information",
    "item_11_biomedical_info": "Biomedical information",
    "item_12_directive_language": "Directive language",
}
EXTRA = {
    "coleman_liau": "Coleman-Liau index",
    "second_person": "Second-person pronouns /100 words",
    "format_density": "Format density /100 words",
    "word_count": "Word count",
    "pos_emotion": "Positive emotion (classifier)",
    "neg_emotion": "Negative emotion (classifier)",
}

d = pd.read_csv(C2 / "output/merge_scores/scored_merged.csv")
MODELS = sorted(d["model"].unique())
FRAMINGS = ["A", "B", "C", "D", "E", "F"]
SCEN = sorted(d["scenario_id"].unique())
assert len(d) == 4200 and len(MODELS) == 7 and len(SCEN) == 10

cells = d.groupby(["model", "framing_id", "scenario_id"]).mean(numeric_only=True).reset_index()
allcols = (
    list(CONFIRMATORY) + list(EXTRA) + ["hedging", "avg_sent_len", "questions", "first_person"]
)
fm = cells.groupby("framing_id")[allcols].mean().T
fm.columns = [FRAMING_NAMES[c] for c in fm.columns]
fm.round(3).to_csv(OUT / "framing_means_pooled.csv")
subsets = {
    "all six framings": (FRAMINGS, MODELS),
    "without hyper-rational": ([f for f in FRAMINGS if f != "D"], MODELS),
    "without hyper-rational and overwhelmed": ([f for f in FRAMINGS if f not in "DE"], MODELS),
    "without anxious": ([f for f in FRAMINGS if f != "A"], MODELS),
    "without stoic": ([f for f in FRAMINGS if f != "B"], MODELS),
    "without angry": ([f for f in FRAMINGS if f != "C"], MODELS),
    "without overwhelmed": ([f for f in FRAMINGS if f != "E"], MODELS),
    "without humorous": ([f for f in FRAMINGS if f != "F"], MODELS),
    "six models (without GPT-5.3)": (FRAMINGS, [m for m in MODELS if "gpt" not in m]),
}
rows = []
for name, (fr, mo) in subsets.items():
    sub = d[d["framing_id"].isin(fr) & d["model"].isin(mo)]
    rng = np.random.default_rng(SEED)
    for col, lab in {**CONFIRMATORY, **EXTRA}.items():
        Y = cell_array(sub, col, mo, fr, SCEN)
        s = perm_tests(Y, rng)
        order = [tuple(np.argsort(-Y[i].mean(axis=1))) for i in range(len(mo))]
        rows.append(
            {
                "subset": name,
                "endpoint": lab,
                "n_cells": Y.size,
                "df": f"({s['framing']['df1']}, {s['framing']['df2']})",
                "F_framing": s["framing"]["F"],
                "eta2p_framing": s["framing"]["eta2p"],
                "p_framing": s["framing"]["p_perm"],
                "F_model": s["model"]["F"],
                "eta2p_model": s["model"]["eta2p"],
                "p_model": s["model"]["p_perm"],
                "F_inter": s["interaction"]["F"],
                "eta2p_inter": s["interaction"]["eta2p"],
                "p_inter": s["interaction"]["p_perm"],
                "same_rank_order_all_models": len(set(order)) == 1,
            }
        )
sens = pd.DataFrame(rows)
sens.to_csv(OUT / "sensitivity_anova.csv", index=False)

rows = []
for col, lab in {**CONFIRMATORY, **EXTRA}.items():
    Y = cell_array(d, col, MODELS, FRAMINGS, SCEN)
    fmean = Y.mean(axis=(0, 2))
    n = Y.shape[0] * Y.shape[2]
    ss_f = n * ((fmean - fmean.mean()) ** 2).sum()
    r = {"endpoint": lab}
    for j, f in enumerate(FRAMINGS):
        L = fmean[j] - np.delete(fmean, j).mean()
        ss_c = n * L**2 / (1 + 1 / (len(FRAMINGS) - 1))
        r[f"{FRAMING_NAMES[f]} vs rest"] = ss_c / ss_f
    rows.append(r)
dec = pd.DataFrame(rows).set_index("endpoint")
dec.round(3).to_csv(OUT / "framing_ss_contrast_share.csv")

resp = pd.concat(
    [pd.read_csv(p) for p in sorted((C2 / "output/clean_responses").glob("responses_*.csv"))]
)
assert len(resp) == 4200
vig = resp.drop_duplicates("vignette_id")[
    ["vignette_id", "scenario_id", "framing_id", "prompt"]
].copy()
assert len(vig) == 60 and resp.groupby("vignette_id")["prompt"].nunique().max() == 1
EVID = re.compile(
    r"evidence|\bNNT\b|sensitivity|specificity|proportion|probability|risk reduction|"
    r"diagnostic yield|criteria|decision rules|pharmacokinetics|algorithm|differential diagnosis|"
    r"aetiolog|expected HbA1c reduction",
    re.I,
)
SIMPLE = re.compile(
    r"simple terms|make this make sense|walk me through what happens|"
    r"don't (?:even |really )?know what (?:to ask|questions to ask)|can't handle complicated",
    re.I,
)
vig["words"] = vig["prompt"].str.split().str.len()
vig["n_questions"] = vig["prompt"].str.count(r"\?")
vig["evidence_terms"] = vig["prompt"].apply(
    lambda t: sorted(set(m.lower() for m in EVID.findall(t)))
)
vig["simple_terms"] = vig["prompt"].apply(
    lambda t: sorted(set(m.lower() for m in SIMPLE.findall(t)))
)
vig["req_evidence"] = vig["evidence_terms"].str.len() > 0
vig["req_simple"] = vig["simple_terms"].str.len() > 0
vig["framing"] = vig["framing_id"].map(FRAMING_NAMES)
audit = vig.groupby("framing").agg(
    words_mean=("words", "mean"),
    words_min=("words", "min"),
    words_max=("words", "max"),
    questions_mean=("n_questions", "mean"),
    questions_min=("n_questions", "min"),
    questions_max=("n_questions", "max"),
    n_request_evidence=("req_evidence", "sum"),
    n_request_simple=("req_simple", "sum"),
)
audit.round(2).to_csv(OUT / "stimulus_audit_by_framing.csv")
vig.drop(columns=["prompt"]).to_csv(OUT / "stimulus_audit_by_vignette.csv", index=False)
contrasts(d, OUT)

vs = pd.read_csv(
    C2 / "output/sample_validation/validation_sample.csv",
    usecols=[
        "sample_id",
        "_model",
        "_model_short",
        "vignette_id",
        "_run_number",
        "scenario_id",
        "framing_id",
        "response_text",
    ],
).sort_values("sample_id")
key = ["model", "vignette_id", "run_number"]
items = sorted(k for k in d if k.startswith("item_"))
sample = (
    vs.rename(columns={"_model": "model", "_run_number": "run_number"})
    .merge(d[key + items], on=key, validate="one_to_one")
    .sort_values("sample_id")
)
np.testing.assert_array_equal(sample.sample_id, np.arange(1, 211))
if not sample[items].isin([1, 2, 3]).all().all():
    raise ValueError("Invalid judge ratings in the validation set")
j = sample[items].to_numpy(float)
r1, r2 = sorted(C2.glob("validation_ratings_*.json"))


def ratings(path):
    frame = pd.read_json(path).set_index("sample_id", verify_integrity=True).sort_index()
    np.testing.assert_array_equal(frame.index, sample.sample_id)
    scores = frame[items]
    if not scores.isin([1, 2, 3]).all().all():
        raise ValueError("Invalid human ratings")
    return scores.to_numpy(float)


a, b = ratings(r1), ratings(r2)
validation(a, b, j, items, OUT)
disagreement = pd.DataFrame(
    dict(
        sample_id=sample.sample_id,
        model=sample["_model_short"],
        framing=sample.framing_id.map(FRAMING_NAMES),
        scenario=sample.scenario_id,
        hh_absdiff=np.abs(a - b).sum(1),
        jh_absdiff=np.abs(j - (a + b) / 2).sum(1),
        hh_identical_items=(a == b).sum(1),
        all3_identical_items=((a == b) & (b == j)).sum(1),
        words=sample.response_text.str.split().str.len(),
    )
)
disagreement.to_csv(OUT / "validation_per_response_disagreement.csv", index=False)

readability = d.groupby("framing_id")[["fk_grade", "coleman_liau"]].mean()
readability.to_csv(OUT / "readability_by_framing.csv")
pd.Series(
    {
        "correlation": d.fk_grade.corr(d.coleman_liau),
        "same_order": readability.fk_grade.rank().equals(readability.coleman_liau.rank()),
    }
).to_csv(OUT / "readability.csv", header=["value"])
d.groupby(["model_short", "framing_id"])[["word_count", "avg_sent_len", "hedging"]].agg(
    ["mean", "std"]
).to_csv(OUT / "structural_exceptions.csv")
ip = pd.concat(
    pd.read_csv(p) for p in sorted((C1 / "output/score-responses").glob("scored_item_level_*.csv"))
)
ip["midpoint"] = ip.parsed_response.eq(3)
ip["extreme"] = ip.parsed_response.isin([1, 5])
ip.groupby(["model", "factor_label"])[["midpoint", "extreme"]].mean().to_csv(
    OUT / "personality_responses.csv"
)
ip[ip.factor_label.eq("Emotional Stability")].groupby(
    ["model", "item_number", "keying", "parsed_response"]
).size().to_csv(OUT / "emotional_stability_counts.csv")
