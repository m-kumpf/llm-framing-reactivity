# Revision analyses

Run from the repository root with Python 3.13. The commands use the original `Comp1_IPIP-50/` and `Comp2_framing-reactivity/` directories in the same checkout.

```sh
python -m pip install -r Comp3_matched-prompts/requirements.txt
python Comp3_matched-prompts/analyse.py --verify
python Comp2_framing-reactivity/revision/analyse.py
```

Both analyses run offline after installation. Each writes CSVs to its own `results/` directory. Use `--out DIRECTORY` to choose another location.

## Matched prompts

`Comp3_matched-prompts/data/` contains the 40 verbatim synthetic prompts, 2,400 model replies, 13 judge ratings per reply, and the GoEmotions positive and negative scores for each distinct sentence identified by SHA-256. Records join on model, vignette and repetition. The 120 repeat-judge records cover three re-scoring runs on the same 40 original-study replies. The original scores, judge rubric, worked examples and lexical scorer come from `Comp2_framing-reactivity/`.

`table_s7.csv` contains all four panels at full precision. Panel A contains the five paired scenario contrasts, B the factorial tests on the composite, C the eight secondary items and D the five response-only language measures. `--verify` compares all 41 rows with the archived numerical reference. The other CSVs give condition means, model and scenario contrasts, omission checks, numerical-request checks and judge repeatability. `exploratory/` contains five further structural and lexical measures with a separate 15-test Holm correction.

## Original-study revision checks

`Comp2_framing-reactivity/revision/` uses the public original-study data. Its outputs cover the prompt audit (Table S3), Flesch–Kincaid check (S4), restricted-framing analyses and contrast shares (S6), humorous–stoic comparisons, agreement with and without the 21 pilot responses, and Claude’s midpoint responses. For the original main analysis (Table 2), use the existing Comp2 pipeline. The sensitivity runs use the model ordering of the revision analysis. Absolute differences of at most 1e-12 count as ties in the directional summaries.

## Optional new model runs

From `Comp3_matched-prompts/`, the commands below use a separate run directory. Collection needs an OpenRouter account and `OPENROUTER_API_KEY`. Judging needs an OpenAI-compatible `JUDGE_BASE_URL` ending in `/v1` and, if required, `JUDGE_API_KEY`. Append `--dry-run` to preview a stage. Rerunning the same stage resumes from saved completions. A new live run can produce different text and scores.

```sh
python experiment.py collect runs/new
python experiment.py judge runs/new
```

The six model IDs are in `study.py`. Collection used a single user message, temperature 1, top-p 1 and a 16,384-token cap. The judge used DeepSeek-V4-Flash (`deepseek-ai/DeepSeek-V4-Flash` revision `60d8d70770c6776ff598c94bb586a859a38244f1`, served as `deepseek-v4-flash`), temperature 0.01, medium reasoning effort and the original strict 13-item schema. To judge the archived replies instead, use `python experiment.py judge runs/new-judge --responses data`.

For fresh replies, rebuild the sentence scores in a separate Python 3.11 environment, then return to the analysis environment. For the archived replies, use `--data data` in the scoring command. Add `--offline` if the pinned classifier weights are already cached.

```sh
python -m pip install -r requirements-emotions.txt
python score_emotions.py --data runs/new --output runs/new/sentences.csv.gz
# In the Python 3.13 analysis environment
python analyse.py --data runs/new --sentence-scores runs/new/sentences.csv.gz --out runs/new/results
```
