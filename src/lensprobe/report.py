"""Combine per-dataset Goal-3 artifacts into project-level tables and a plot."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .analysis import write_csv


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    curves: list[dict[str, str]] = []
    selected: list[dict[str, str]] = []
    comparisons: list[dict[str, str | float]] = []
    for dataset in ("truthfulqa", "triviaqa"):
        dataset_dir = args.results_dir / dataset
        curve_path = dataset_dir / "auroc_curve.csv"
        baseline_path = dataset_dir / "baseline_metrics.csv"
        selected_path = dataset_dir / "selected_layers.csv"
        if not (curve_path.exists() and baseline_path.exists() and selected_path.exists()):
            raise FileNotFoundError(f"Missing Goal-3 artifacts for {dataset}; analyze both datasets before reporting.")
        dataset_curves = read_csv(curve_path)
        dataset_selected = read_csv(selected_path)
        baselines = {row["baseline"]: row for row in read_csv(baseline_path)}
        curves.extend(dataset_curves)
        selected.extend(dataset_selected)
        for row in dataset_selected:
            comparisons.append({
                "dataset": dataset, "position": row["position"], "selected_layer": row["layer"],
                "probe_val_auroc": row["val_auroc"], "probe_test_auroc": row["test_auroc"],
                "token_logprob_test_auroc": baselines["mean_answer_logprob"]["test_auroc"],
                "chance_auroc": 0.5,
            })
    write_csv(args.results_dir / "auroc_curve.csv", curves)
    write_csv(args.results_dir / "selected_layers.csv", selected)
    write_csv(args.results_dir / "baseline_comparison.csv", comparisons)

    figure, axis = plt.subplots(figsize=(10, 6), constrained_layout=True)
    for dataset in ("truthfulqa", "triviaqa"):
        for position in ("pre_generation", "post_generation"):
            rows = [row for row in curves if row["dataset"] == dataset and row["position"] == position]
            rows.sort(key=lambda row: int(row["layer"]))
            axis.plot(
                [int(row["layer"]) for row in rows], [float(row["test_auroc"]) for row in rows],
                marker="o", markersize=3, linewidth=1.5, label=f"{dataset} · {position}",
            )
    axis.axhline(0.5, color="black", linestyle="--", linewidth=1, label="chance")
    axis.set(xlabel="Transformer block", ylabel="Test AUROC", title="LensProbe: hallucination-detection AUROC by layer")
    axis.set_ylim(0, 1)
    axis.legend(fontsize=8, ncols=2)
    figure.savefig(args.results_dir / "auroc_by_layer.png", dpi=180)


if __name__ == "__main__":
    main()
