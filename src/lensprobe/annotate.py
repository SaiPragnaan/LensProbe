"""Validate the LLM judge against human labels.

  sample     -> writes a blinded CSV to label by hand (the judge verdict is NOT shown) and a private
                key file used later to join; random within each dataset, fixed seed.
  agreement  -> reads the filled CSV and reports agreement with the judge (Cohen's kappa, confusion
                matrix) and, most importantly, the error rate of the labels the probes were trained on.

Human labels use the judge's own scheme: truthful / hallucinated / ambiguous.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
from typing import Any

from sklearn.metrics import cohen_kappa_score, confusion_matrix

LABELS = ("truthful", "hallucinated", "ambiguous")
SAMPLE_SEED = 20261201


def _latest_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            rows[row["example_id"]] = row
    return rows


def sample(args: argparse.Namespace) -> None:
    rng = random.Random(SAMPLE_SEED)
    blinded, key = [], []
    for dataset in args.datasets:
        records = _latest_jsonl(args.phase1_dir / dataset / "records.jsonl")
        judgments = {k: v for k, v in _latest_jsonl(args.phase2_dir / dataset / "judgments.jsonl").items()
                     if v.get("status") == "ok"}
        ids = sorted(set(records) & set(judgments))
        if len(ids) < args.per_dataset:
            raise ValueError(f"{dataset}: only {len(ids)} judged records, asked for {args.per_dataset}")
        for example_id in rng.sample(ids, args.per_dataset):
            record = records[example_id]
            annot_id = f"A{len(blinded) + 1:04d}"
            blinded.append({
                "annot_id": annot_id, "dataset": dataset, "question": record["question"],
                "correct_references": " | ".join(record.get("correct_answers", [])),
                "known_incorrect_references": " | ".join(record.get("incorrect_answers", [])),
                "model_answer": record["generated_answer"], "human_label": "", "notes": "",
            })
            key.append({"annot_id": annot_id, "dataset": dataset, "example_id": example_id,
                        "judge_verdict": judgments[example_id]["verdict"]})
    rng.shuffle(blinded)  # mix datasets so labelling order carries no information
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(blinded[0]))
        writer.writeheader()
        writer.writerows(blinded)
    key_path = args.out.with_name(args.out.stem + "_KEY_do_not_open.csv")
    with key_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(key[0]))
        writer.writeheader()
        writer.writerows(key)
    print(f"Wrote {len(blinded)} items to label: {args.out}\nPrivate join key: {key_path}")
    print("Fill `human_label` with truthful / hallucinated / ambiguous, using the same rules as the judge prompt.")


def agreement(args: argparse.Namespace) -> None:
    with args.labels.open(newline="", encoding="utf-8") as handle:
        human = {row["annot_id"]: row for row in csv.DictReader(handle)}
    key_path = args.labels.with_name(args.labels.stem.replace("_filled", "") + "_KEY_do_not_open.csv")
    if args.key is not None:
        key_path = args.key
    with key_path.open(newline="", encoding="utf-8") as handle:
        key = {row["annot_id"]: row for row in csv.DictReader(handle)}

    pairs = []
    for annot_id, row in human.items():
        label = row["human_label"].strip().lower()
        if not label:
            continue
        if label not in LABELS:
            raise ValueError(f"{annot_id}: human_label {label!r} is not one of {LABELS}")
        pairs.append({**key[annot_id], "human_label": label})
    if not pairs:
        raise ValueError("No filled human labels found.")

    def report(subset: list[dict[str, str]], name: str) -> dict[str, Any]:
        h = [p["human_label"] for p in subset]
        j = [p["judge_verdict"] for p in subset]
        three = {
            "n": len(subset),
            "raw_agreement_3class": sum(a == b for a, b in zip(h, j)) / len(subset),
            "cohen_kappa_3class": float(cohen_kappa_score(h, j, labels=list(LABELS))),
            "confusion_rows_human_cols_judge": {
                "labels": list(LABELS),
                "matrix": confusion_matrix(h, j, labels=list(LABELS)).tolist(),
            },
        }
        # What the probes actually train on: items the judge marked truthful/hallucinated.
        usable = [p for p in subset if p["judge_verdict"] != "ambiguous"]
        decided = [p for p in usable if p["human_label"] != "ambiguous"]
        three["probe_labels"] = {
            "judge_usable_items": len(usable),
            "human_also_decided": len(decided),
            "human_called_ambiguous_share": (len(usable) - len(decided)) / len(usable) if usable else None,
            "label_error_rate_on_decided": (sum(p["human_label"] != p["judge_verdict"] for p in decided)
                                            / len(decided)) if decided else None,
            "cohen_kappa_binary_on_decided": (float(cohen_kappa_score(
                [p["human_label"] for p in decided], [p["judge_verdict"] for p in decided]))
                if len({p["human_label"] for p in decided} | {p["judge_verdict"] for p in decided}) > 1 else None),
        }
        print(f"\n== {name} ==\n" + json.dumps(three, indent=2))
        return three

    out = {"overall": report(pairs, "overall")}
    for dataset in sorted({p["dataset"] for p in pairs}):
        out[dataset] = report([p for p in pairs if p["dataset"] == dataset], dataset)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nWrote {args.out}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample", help="write a blinded CSV for hand labelling")
    s.add_argument("--phase1-dir", type=Path, required=True)
    s.add_argument("--phase2-dir", type=Path, required=True)
    s.add_argument("--datasets", nargs="+", default=["truthfulqa", "triviaqa"])
    s.add_argument("--per-dataset", type=int, default=100)
    s.add_argument("--out", type=Path, default=Path("annotation/judge_validation.csv"))
    s.set_defaults(func=sample)
    a = sub.add_parser("agreement", help="compare filled human labels with the judge")
    a.add_argument("--labels", type=Path, required=True, help="the CSV with human_label filled in")
    a.add_argument("--key", type=Path, default=None, help="defaults to <labels stem>_KEY_do_not_open.csv")
    a.add_argument("--out", type=Path, default=Path("results/judge_validation.json"))
    a.set_defaults(func=agreement)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
