"""Goal 3: leakage-safe linear probes over saved LensProbe activations."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .metrics import auroc_ci, error_at_coverage, paired_auroc_difference, risk_coverage

SPLIT_SEED = 20260915
POSITIONS = {
    "pre_generation": "pre_generation.npy",
    "post_generation": "post_generation.npy",
}


def read_jsonl_latest(
    path: Path, *, id_field: str = "example_id"
) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                row = json.loads(line)
                row_id = row[id_field]
            except (json.JSONDecodeError, KeyError) as exc:
                raise ValueError(f"Invalid {path}:{line_number}") from exc
            rows[row_id] = row
    return rows


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def fingerprint(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def validate_activations(
    paths: dict[str, Path], *, record_count: int
) -> tuple[dict[str, np.ndarray], int, int]:
    arrays = {
        position: np.load(path, mmap_mode="r") for position, path in paths.items()
    }
    shapes = {position: array.shape for position, array in arrays.items()}
    if any(len(shape) != 3 for shape in shapes.values()):
        raise ValueError(
            f"Activations must be rank-3 (N, layers, hidden_size), got {shapes}"
        )
    if any(shape[0] != record_count for shape in shapes.values()):
        raise ValueError(
            f"Activation N does not match record count {record_count}: {shapes}"
        )
    if len(set(shapes.values())) != 1:
        raise ValueError(f"Pre/post activation shapes differ: {shapes}")
    _, layers, hidden_size = next(iter(shapes.values()))
    if layers < 1 or hidden_size < 1:
        raise ValueError(f"Invalid activation shape: {shapes}")
    return arrays, layers, hidden_size


def assemble(
    records_path: Path, judgments_path: Path, activation_dir: Path, output_dir: Path
) -> tuple[list[dict[str, Any]], int, dict[str, np.ndarray], int, int]:
    records_by_id = read_jsonl_latest(records_path)
    records = sorted(records_by_id.values(), key=lambda row: row["row_index"])
    row_indices = [row["row_index"] for row in records]
    if row_indices != list(range(len(records))):
        raise ValueError(
            "Goal-1 records must have one contiguous row_index per activation row."
        )
    if len(row_indices) != len(set(row_indices)):
        raise ValueError(
            "Duplicate record row_index values; refusing ambiguous activation join."
        )
    arrays, layers, hidden_size = validate_activations(
        {
            position: activation_dir / filename
            for position, filename in POSITIONS.items()
        },
        record_count=len(records),
    )

    judgments = read_jsonl_latest(judgments_path)
    eligible: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    missing = []
    for record in records:
        judgment = judgments.get(record["example_id"])
        if judgment is None or judgment.get("status") != "ok":
            missing.append(record["example_id"])
            continue
        if judgment.get("row_index") != record["row_index"]:
            raise ValueError(
                f"row_index disagreement for {record['example_id']}; refusing mismatched join."
            )
        row = {
            "example_id": record["example_id"],
            "row_index": record["row_index"],
            "label_hallucinated": int(bool(judgment.get("hallucinated"))),
            "verdict": judgment.get("verdict"),
            "usable_for_probe": bool(judgment.get("usable_for_probe")),
            "mean_answer_logprob": record.get("mean_answer_logprob"),
            "p_true": record.get("p_true"),
            "question": record.get("question", ""),
            "generated_answer": record.get("generated_answer", ""),
        }
        (eligible if row["usable_for_probe"] else excluded).append(row)
    if missing:
        raise ValueError(
            f"{len(missing)} Goal-1 records lack a successful judge label; finish Goal 2 before training."
        )
    if not eligible:
        raise ValueError("No usable labels remain after excluding ambiguous judgments.")
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "eligible_examples.csv", eligible)
    write_csv(output_dir / "excluded_ambiguous.csv", excluded)
    return eligible, len(excluded), arrays, layers, hidden_size


def make_or_load_split(
    examples: list[dict[str, Any]], split_path: Path
) -> dict[str, list[str]]:
    ids = [row["example_id"] for row in examples]
    labels = np.array([row["label_hallucinated"] for row in examples])
    class_counts = {str(label): int((labels == label).sum()) for label in (0, 1)}
    if min(class_counts.values()) < 5:
        raise ValueError(
            f"Need at least 5 examples in each class for a 60/20/20 stratified split; got {class_counts}"
        )
    expected_fingerprint = fingerprint(
        [f"{row['example_id']}:{row['label_hallucinated']}" for row in examples]
    )
    if split_path.exists():
        saved = json.loads(split_path.read_text())
        if saved.get("eligible_ids_sha256") != expected_fingerprint:
            raise ValueError(
                "Existing split does not match current eligible examples; refusing to silently redraw it."
            )
        split = saved["splits"]
        split_sets = [set(values) for values in split.values()]
        if set().union(*split_sets) != set(ids) or sum(
            len(values) for values in split_sets
        ) != len(ids):
            raise ValueError(
                "Existing split does not cover exactly the current eligible examples."
            )
        return split

    train_ids, holdout_ids, train_y, holdout_y = train_test_split(
        ids, labels, test_size=0.4, random_state=SPLIT_SEED, stratify=labels
    )
    val_ids, test_ids = train_test_split(
        holdout_ids, test_size=0.5, random_state=SPLIT_SEED, stratify=holdout_y
    )
    split = {"train": list(train_ids), "val": list(val_ids), "test": list(test_ids)}
    atomic_json(
        split_path,
        {
            "schema_version": 1,
            "seed": SPLIT_SEED,
            "ratios": {"train": 0.6, "val": 0.2, "test": 0.2},
            "eligible_ids_sha256": expected_fingerprint,
            "class_counts": class_counts,
            "splits": split,
        },
    )
    return split


def split_indices(
    examples: list[dict[str, Any]], split: dict[str, list[str]]
) -> dict[str, np.ndarray]:
    index_by_id = {row["example_id"]: index for index, row in enumerate(examples)}
    return {
        name: np.array([index_by_id[example_id] for example_id in ids], dtype=int)
        for name, ids in split.items()
    }


def fit_probe(
    x_train: np.ndarray, y_train: np.ndarray
) -> tuple[StandardScaler, LogisticRegression]:
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(x_train)
    # v1 behaviour first (max_iter=1000). Larger models' activations occasionally need more
    # iterations; only then retry with a higher cap, so converged fits are identical to v1.
    for max_iter in (1000, 10000):
        model = LogisticRegression(
            class_weight="balanced", max_iter=max_iter, solver="lbfgs", random_state=SPLIT_SEED
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            try:
                model.fit(train_scaled, y_train)
            except ConvergenceWarning:
                continue
        return scaler, model
    raise RuntimeError("Logistic probe failed to converge even with max_iter=10000.")


def score(
    model: LogisticRegression, scaler: StandardScaler, x: np.ndarray, y: np.ndarray
) -> tuple[float, float]:
    probability = model.predict_proba(scaler.transform(x))[:, 1]
    return float(roc_auc_score(y, probability)), float(
        accuracy_score(y, probability >= 0.5)
    )


def results_dir_for(results_dir: Path, model_tag: str | None, dataset: str) -> Path:
    """v1 layout (results/<dataset>) when no tag is given; v2 layout results/<model_tag>/<dataset>."""
    return results_dir / model_tag / dataset if model_tag else results_dir / dataset


def analyze(args: argparse.Namespace) -> None:
    output_dir = results_dir_for(args.results_dir, args.model_tag, args.dataset)
    examples, excluded_count, arrays, layers, hidden_size = assemble(
        args.records, args.judgments, args.activation_dir, output_dir
    )
    split = make_or_load_split(examples, output_dir / f"split_{args.dataset}.json")
    indices = split_indices(examples, split)
    labels = np.array([row["label_hallucinated"] for row in examples], dtype=int)
    row_indices = np.array([row["row_index"] for row in examples], dtype=int)
    balance = {
        "dataset": args.dataset,
        "eligible_examples": len(examples),
        "excluded_ambiguous": excluded_count,
        "truthful": int((labels == 0).sum()),
        "hallucinated": int((labels == 1).sum()),
        "activation_layers": layers,
        "hidden_size": hidden_size,
    }
    atomic_json(output_dir / "data_summary.json", balance)

    curve_rows: list[dict[str, Any]] = []
    saved_parameters: dict[str, np.ndarray] = {}
    for position, array in arrays.items():
        x = np.asarray(array[row_indices], dtype=np.float32)
        coefficients = np.empty((layers, hidden_size), dtype=np.float32)
        intercepts = np.empty(layers, dtype=np.float32)
        scaler_means = np.empty((layers, hidden_size), dtype=np.float32)
        scaler_scales = np.empty((layers, hidden_size), dtype=np.float32)
        for layer in range(layers):
            scaler, model = fit_probe(
                x[indices["train"], layer, :], labels[indices["train"]]
            )
            coefficients[layer] = model.coef_[0].astype(np.float32)
            intercepts[layer] = model.intercept_[0]
            scaler_means[layer] = scaler.mean_.astype(np.float32)
            scaler_scales[layer] = scaler.scale_.astype(np.float32)
            val_auc, val_accuracy = score(
                model, scaler, x[indices["val"], layer, :], labels[indices["val"]]
            )
            test_auc, test_accuracy = score(
                model, scaler, x[indices["test"], layer, :], labels[indices["test"]]
            )
            curve_rows.append(
                {
                    "dataset": args.dataset,
                    "position": position,
                    "layer": layer + 1,
                    "val_auroc": val_auc,
                    "test_auroc": test_auc,
                    "val_accuracy": val_accuracy,
                    "test_accuracy": test_accuracy,
                    "n_train": len(indices["train"]),
                    "n_val": len(indices["val"]),
                    "n_test": len(indices["test"]),
                }
            )
        saved_parameters[f"{position}_coefficient"] = coefficients
        saved_parameters[f"{position}_intercept"] = intercepts
        saved_parameters[f"{position}_scaler_mean"] = scaler_means
        saved_parameters[f"{position}_scaler_scale"] = scaler_scales
    write_csv(output_dir / "auroc_curve.csv", curve_rows)
    with (output_dir / "probe_parameters.npz").open("wb") as handle:
        np.savez_compressed(handle, **saved_parameters)

    selected = []
    for position in POSITIONS:
        candidates = [row for row in curve_rows if row["position"] == position]
        best = max(candidates, key=lambda row: (row["val_auroc"], -row["layer"]))
        selected.append(
            {
                **best,
                "selection_rule": "highest validation AUROC; ties choose earlier layer",
            }
        )
    write_csv(output_dir / "selected_layers.csv", selected)

    logprobs = np.array([row["mean_answer_logprob"] for row in examples], dtype=float)
    if not np.isfinite(logprobs).all():
        raise ValueError(
            "Missing/non-finite mean_answer_logprob in eligible records; cannot compute token-probability baseline."
        )
    scalar = (-logprobs).reshape(
        -1, 1
    )  # Lower answer likelihood should mean more likely hallucinated.
    scaler, model = fit_probe(scalar[indices["train"]], labels[indices["train"]])
    val_auc, val_accuracy = score(
        model, scaler, scalar[indices["val"]], labels[indices["val"]]
    )
    test_auc, test_accuracy = score(
        model, scaler, scalar[indices["test"]], labels[indices["test"]]
    )
    baseline_rows = [
        {
            "dataset": args.dataset,
            "baseline": "majority/chance",
            "val_auroc": 0.5,
            "test_auroc": 0.5,
        },
        {
            "dataset": args.dataset,
            "baseline": "mean_answer_logprob",
            "val_auroc": val_auc,
            "test_auroc": test_auc,
            "val_accuracy": val_accuracy,
            "test_accuracy": test_accuracy,
        },
    ]
    write_csv(output_dir / "baseline_metrics.csv", baseline_rows)

    v2_summary = v2_test_analysis(
        args=args,
        output_dir=output_dir,
        examples=examples,
        arrays=arrays,
        indices=indices,
        labels=labels,
        row_indices=row_indices,
        selected=selected,
    )
    atomic_json(
        output_dir / "analysis_manifest.json",
        {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "dataset": args.dataset,
            "records": str(args.records),
            "judgments": str(args.judgments),
            "activation_dir": str(args.activation_dir),
            "probe": {
                "class_weight": "balanced",
                "max_iter": 1000,
                "solver": "lbfgs",
                "split_seed": SPLIT_SEED,
            },
            "probe_parameters": "probe_parameters.npz (coefficient/intercept and train-only scaler parameters for every layer/position)",
            "test_set_policy": "Test AUROC is reported for the fixed, never-used-for-selection split; peak layer is selected only by validation AUROC.",
            "model_tag": args.model_tag,
            "v2": v2_summary,
        },
    )


def probe_risk(
    array: np.ndarray, row_indices: np.ndarray, layer: int, train_idx: np.ndarray, eval_idx: np.ndarray,
    labels: np.ndarray,
) -> np.ndarray:
    """Refit the probe for one layer on the train split and return risk scores for eval rows."""
    x = np.asarray(array[row_indices, layer - 1, :], dtype=np.float32)
    scaler, model = fit_probe(x[train_idx], labels[train_idx])
    return model.predict_proba(scaler.transform(x[eval_idx]))[:, 1]


def v2_test_analysis(
    *, args, output_dir: Path, examples: list[dict[str, Any]], arrays: dict[str, np.ndarray],
    indices: dict[str, np.ndarray], labels: np.ndarray, row_indices: np.ndarray, selected: list[dict[str, Any]],
) -> dict[str, Any]:
    """Test-set-only v2 metrics for the validation-selected layers: bootstrap CIs, paired comparisons
    against baselines, and selective answering. Nothing here influences layer selection."""
    test = indices["test"]
    y_test = labels[test]
    scores: dict[str, np.ndarray] = {}
    layer_for: dict[str, int] = {}
    for row in selected:
        position, layer = row["position"], int(row["layer"])
        layer_for[position] = layer
        scores[f"probe_{position}"] = probe_risk(arrays[position], row_indices, layer, indices["train"], test, labels)

    logprob = np.array([row["mean_answer_logprob"] for row in examples], dtype=float)
    scores["baseline_neg_logprob"] = -logprob[test]
    p_true = np.array([np.nan if row.get("p_true") is None else row["p_true"] for row in examples], dtype=float)
    if np.isfinite(p_true[test]).all():
        scores["baseline_one_minus_p_true"] = 1.0 - p_true[test]

    score_rows = []
    for position, example_index in enumerate(test):
        row = {
            "example_id": examples[example_index]["example_id"],
            "label_hallucinated": int(y_test[position]),
        }
        row.update({name: float(values[position]) for name, values in scores.items()})
        score_rows.append(row)
    write_csv(output_dir / "test_scores.csv", score_rows)

    ci_rows = []
    for name, risk in scores.items():
        ci = auroc_ci(y_test, risk)
        ci_rows.append({"dataset": args.dataset, "method": name,
                        "layer": layer_for.get(name.removeprefix("probe_"), ""), **ci})
    write_csv(output_dir / "test_auroc_ci.csv", ci_rows)

    comparisons = []
    for probe_name in [name for name in scores if name.startswith("probe_")]:
        for baseline_name in [name for name in scores if name.startswith("baseline_")]:
            comparisons.append({"dataset": args.dataset, "probe": probe_name, "baseline": baseline_name,
                                **paired_auroc_difference(y_test, scores[probe_name], scores[baseline_name])})
    if {"probe_post_generation", "probe_pre_generation"} <= set(scores):
        comparisons.append({"dataset": args.dataset, "probe": "probe_post_generation",
                            "baseline": "probe_pre_generation",
                            **paired_auroc_difference(y_test, scores["probe_post_generation"],
                                                      scores["probe_pre_generation"])})
    write_csv(output_dir / "test_paired_differences.csv", comparisons)

    selective_rows, curve_rows = [], []
    for name, risk in scores.items():
        curve = risk_coverage(y_test, risk)
        selective_rows.append({
            "dataset": args.dataset, "method": name, "aurc": curve["aurc"],
            "base_error_full_coverage": curve["base_error"],
            "error_at_80pct_coverage": error_at_coverage(curve, 0.8),
            "error_at_50pct_coverage": error_at_coverage(curve, 0.5),
        })
        curve_rows.extend({"method": name, "coverage": float(c), "selective_error": float(e)}
                          for c, e in zip(curve["coverage"], curve["selective_error"]))
    write_csv(output_dir / "selective_prediction.csv", selective_rows)
    write_csv(output_dir / "risk_coverage_curve.csv", curve_rows)
    return {
        "test_examples": int(len(test)),
        "methods": sorted(scores),
        "selected_layers": layer_for,
        "outputs": ["test_scores.csv", "test_auroc_ci.csv", "test_paired_differences.csv",
                    "selective_prediction.csv", "risk_coverage_curve.csv"],
        "bootstrap": "percentile, 2000 resamples over test examples (both classes required per resample)",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("truthfulqa", "triviaqa"), required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--judgments", type=Path, required=True)
    parser.add_argument("--activation-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--model-tag", default=None,
                        help="Write to results/<model-tag>/<dataset> (v2). Omit for the v1 layout.")
    return parser


def main() -> None:
    analyze(build_parser().parse_args())
