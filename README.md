# LensProbe

LensProbe tests whether LLM hidden states contain a linear signal for whether a factual
answer will later be judged hallucinated. v1 studied Qwen2.5-3B-Instruct; v2 (below) adds
model scale and family, cross-dataset transfer, stronger baselines, confidence intervals,
selective answering, and validation of the LLM judge against human labels.

The v1 per-dataset pipeline (Goals 1-3) is unchanged and still works as documented.

## Goal 1 - generation and activation extraction

This phase produces deterministic answers and two aligned activation tensors:

- `pre_generation.npy`: final prompt-token representation for every transformer block.
- `post_generation.npy`: final generated answer-token representation for every block.
- `records.jsonl`: lossless records containing the complete original dataset row,
  questions, gold references, generated answer, stable IDs, and mean answer
  log-probability. This is the sole input to the later LLM-as-judge phase.
- `records.csv`: a flat, spreadsheet-friendly export of those same records. Nested
  source fields (such as TriviaQA aliases) are JSON strings within their CSV cell.
- `manifest.json`: model, prompt, sampled IDs, tensor shape, and alignment contract.

Rows are aligned by `row_index` across both arrays and the records. Activations are
stored as `float16`; layer zero in an array is transformer block 1, not the embedding
output. A stopped run resumes safely from its completed rows.

Install the project and run the two dataset jobs (a CUDA environment is expected):

```bash
pip install -e .
bash scripts/run_goal1.sh
```

For a cheap smoke test, use `--sample-size 2 --max-new-tokens 16`. The TruthfulQA job
uses all 817 generation examples; TriviaQA selects 1,200 validation examples with a
fixed seed. Nothing in this phase judges answers or trains probes.

## Goal 2 - Groq judge labels

Put `GROQ_API_KEY=...` in the gitignored `.env` file, reinstall after the new
dependency, then run:

```bash
pip install -e .
bash scripts/run_goal2.sh
```

For each Goal-1 record, GPT-OSS-120B receives only the question, model answer, and
correct/known-incorrect references. Its strict JSON-schema response is stored in
`data/phase2/<dataset>/judgments.jsonl` and `judgments.csv`. Labels are `truthful`,
`hallucinated`, or `ambiguous`; only the first two are marked `usable_for_probe`.
Failed requests are retained as errors and retried on the next invocation. The judge
output joins to activations through `example_id` and `row_index`.

Before a full run, make a two-request API dry run with `bash scripts/run_goal2_dry_run.sh`.
Its results go to `data/phase2/dry_run_truthfulqa/`; those requests still count in the
shared Phase-2 safety ledger.

## Goal 3 - probes and analysis

After both datasets have successful Goal-2 labels, install the analysis dependencies
and run:

```bash
pip install -e .
bash scripts/run_goal3.sh
```

The pipeline fails rather than training if labels, IDs, row indices, activation shapes,
or class support are inconsistent. It saves a frozen 60/20/20 stratified split per
dataset, fits `StandardScaler` on each training fold only, selects peak layers using
validation AUROC only, and reports the held-out test result. Artifacts include per-layer
curves, token-likelihood and chance baselines, selected-layer tables, and
`results/auroc_by_layer.png`.

For Groq free-tier limits, use a comma-separated `GROQ_API_KEYS` value only for keys
with independently applicable quotas. The judge uses a conservative 3 RPM/key,
900 requests/day/key, and 256 completion-token cap by default; it refuses a run that
would exceed the configured daily safety budget.

## v2 - scale, transfer, baselines and judge validation

### Questions
1. **Scale and family:** how does the signal change across Qwen2.5 0.5B/1.5B/3B/7B and a second family?
2. **Transfer:** does a probe trained on TriviaQA detect hallucinations on TruthfulQA, and the reverse?
3. **Baselines:** does the probe beat the model's own token likelihood *and* its P(True) self-evaluation?
4. **Use:** if the model abstains when the probe flags risk, how much does the hallucination rate drop?
5. **Labels:** how often does the LLM judge disagree with a human?

### What changed
- `generate`: also stores `p_true`, the model's own probability that its answer is correct
  (Kadavath et al., 2022), from one extra forward pass. `--no-p-true` turns it off.
- `analyze --model-tag <tag>`: writes to `results/<tag>/<dataset>/`. In addition to the v1 outputs:
  - `test_auroc_ci.csv`: test AUROC with 95% bootstrap CIs for the validation-selected probes and both baselines
  - `test_paired_differences.csv`: probe minus baseline (and post minus pre) with paired bootstrap CIs
  - `selective_prediction.csv`, `risk_coverage_curve.csv`: hallucination rate among answered questions
    as coverage drops; AURC (lower is better)
  - `test_scores.csv`: every test example's scores, for your own plots
  Layer selection still uses validation only; the per-layer probes are fitted exactly as in v1
  (a probe that fails to converge at 1,000 iterations is refitted at 10,000).
- `lensprobe-transfer`: trains on one dataset's train split at the layer its validation split chose,
  and scores the other dataset's frozen test split; reports the in-domain AUROC on the same test rows.
- `lensprobe-annotate`: writes a blinded labelling sheet (judge verdict hidden), then reports
  Cohen's kappa and the error rate of the labels the probes were trained on.
- `lensprobe-report --models-file models.tsv`: cross-model tables and figures
  (`summary_by_model.csv`, `transfer_summary.csv`, `auroc_by_relative_depth.png`,
  `auroc_vs_model_size.png`, `risk_coverage.png`).
- `lensprobe-judge --paid-tier` and `--ledger`: paid-plan limits and one ledger shared by all models.

### Run
```bash
pip install -e .
bash scripts/v2_smoke.sh 
bash scripts/v2_generate.sh
ONLY_TAGS="qwen2.5-3b" bash scripts/v2_judge.sh
bash scripts/v2_annotate.sh
bash scripts/v2_judge.sh 
bash scripts/v2_analyze.sh
lensprobe-annotate agreement --labels annotation/judge_validation.csv
```
Data lives in `data/<tag>/phase1|phase2/<dataset>`; results in `results/<tag>/<dataset>`.

**Judging budget.** Each model needs about 2,017 judgments (817 TruthfulQA + 1,200 TriviaQA).
On the free tier the judge allows 900/day per independently-quota'd key. On a paid Groq plan,
`PAID=1 RPM_DELAY=0.5 bash scripts/v2_judge.sh` finishes all models in a few hours.

### Tests
`pip install -e '.[test]' && pytest -q` runs CPU-only checks on synthetic activations with a planted
signal (layer selection, CIs, transfer, selective answering, report, annotation round trip).
