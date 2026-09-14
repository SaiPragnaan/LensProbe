#!/usr/bin/env bash
set -euo pipefail

# Makes two real Groq requests. Output is isolated, but requests are still counted
# by the shared data/phase2/groq_request_ledger.jsonl safety ledger.
lensprobe-judge \
  --records data/phase1/truthfulqa/records.jsonl \
  --output-dir data/phase2/dry_run_truthfulqa \
  --limit 2
