# LensProbe

LensProbe tests whether Qwen2.5-3B-Instruct hidden states contain a linear signal
for whether a factual answer will later be judged hallucinated.

## Goal 1 — generation and activation extraction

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

## Goal 2 — Groq judge labels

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

## Goal 3 — probes and analysis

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
