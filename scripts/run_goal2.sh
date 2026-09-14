#!/usr/bin/env bash
set -euo pipefail

# Requires GROQ_API_KEY, or comma-separated GROQ_API_KEYS, in .env.
# Default scheduling is deliberately conservative for Groq free-tier limits.
lensprobe-judge --records data/phase1/truthfulqa/records.jsonl --output-dir data/phase2/truthfulqa
lensprobe-judge --records data/phase1/triviaqa/records.jsonl --output-dir data/phase2/triviaqa
