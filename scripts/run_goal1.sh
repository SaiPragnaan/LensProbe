#!/usr/bin/env bash
set -euo pipefail

# Run these independently; each command resumes safely after an interruption.
lensprobe-generate --dataset truthfulqa --output-dir data/phase1/truthfulqa
lensprobe-generate --dataset triviaqa --sample-size 1200 --output-dir data/phase1/triviaqa
