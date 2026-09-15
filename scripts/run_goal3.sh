#!/usr/bin/env bash
set -euo pipefail

lensprobe-analyze \
  --dataset truthfulqa \
  --records data/phase1/truthfulqa/records.jsonl \
  --judgments data/phase2/truthfulqa/judgments.jsonl \
  --activation-dir data/phase1/truthfulqa \
  --results-dir results

lensprobe-analyze \
  --dataset triviaqa \
  --records data/phase1/triviaqa/records.jsonl \
  --judgments data/phase2/triviaqa/judgments.jsonl \
  --activation-dir data/phase1/triviaqa \
  --results-dir results

lensprobe-report --results-dir results
