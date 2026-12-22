"""Combine per-dataset Goal-3 artifacts into project-level tables and a plot."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .analysis import write_csv


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_models(path: Path) -> list[dict[str, str]]:
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        tag, hf_id, params, family = (part.strip() for part in line.split("\t"))
        rows.append({"tag": tag, "hf_id": hf_id, "params_b": params, "family": family})
    return rows


DATASETS = ("truthfulqa", "triviaqa")
METHOD_LABELS = {
    "probe_post_generation": "Probe (post-generation)",
    "probe_pre_generation": "Probe (pre-generation)",
    "baseline_neg_logprob": "Token likelihood",
    "baseline_one_minus_p_true": "P(True) self-eval",
}


def report_v2(results_dir: Path, models_file: Path, main_tag: str | None) -> None:
    """Cross-model tables and figures for the v2 layout results/<tag>/<dataset>."""
    models = [m for m in read_models(models_file) if (results_dir / m["tag"]).exists()]
    if not models:
        raise FileNotFoundError(f"No analysed models from {models_file} under {results_dir}.")
    summary: list[dict[str, str | float]] = []
    for m in models:
        for dataset in DATASETS:
            d = results_dir / m["tag"] / dataset
            if not (d / "test_auroc_ci.csv").exists():
                continue
            ci = {row["method"]: row for row in read_csv(d / "test_auroc_ci.csv")}
            sel = {row["method"]: row for row in read_csv(d / "selective_prediction.csv")}
            n_layers = int(json.loads((d / "data_summary.json").read_text())["activation_layers"])
            for method, row in ci.items():
                layer = row.get("layer") or ""
                summary.append({
                    "model_tag": m["tag"], "params_b": float(m["params_b"]), "family": m["family"],
                    "dataset": dataset, "method": method, "layer": layer, "n_layers": n_layers,
                    "relative_depth": (int(layer) / n_layers) if layer else "",
                    "test_auroc": float(row["auroc"]), "ci_low": float(row["ci_low"]), "ci_high": float(row["ci_high"]),
                    "n_test": int(row["n"]), "aurc": float(sel[method]["aurc"]),
                    "error_at_80pct_coverage": float(sel[method]["error_at_80pct_coverage"]),
                    "base_error": float(sel[method]["base_error_full_coverage"]),
                })
    write_csv(results_dir / "summary_by_model.csv", summary)

    transfer_rows = []
    for m in models:
        path = results_dir / m["tag"] / "transfer.csv"
        if path.exists():
            transfer_rows.extend(read_csv(path))
    if transfer_rows:
        write_csv(results_dir / "transfer_summary.csv", transfer_rows)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, constrained_layout=True)
    for axis, dataset in zip(axes, DATASETS):
        for m in models:
            path = results_dir / m["tag"] / dataset / "auroc_curve.csv"
            if not path.exists():
                continue
            rows = [r for r in read_csv(path) if r["position"] == "post_generation"]
            rows.sort(key=lambda r: int(r["layer"]))
            n = len(rows)
            axis.plot([int(r["layer"]) / n for r in rows], [float(r["test_auroc"]) for r in rows],
                      linewidth=1.6, label=f"{m['tag']} ({m['params_b']}B)")
        axis.axhline(0.5, color="black", linestyle="--", linewidth=0.8)
        axis.set(title=dataset, xlabel="Relative depth (layer / #layers)", ylim=(0.4, 1.0))
    axes[0].set_ylabel("Test AUROC (post-generation probe)")
    axes[1].legend(fontsize=8, loc="lower right")
    figure.savefig(results_dir / "auroc_by_relative_depth.png", dpi=180)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, constrained_layout=True)
    for axis, dataset in zip(axes, DATASETS):
        for method in METHOD_LABELS:
            pts = sorted([r for r in summary if r["dataset"] == dataset and r["method"] == method],
                         key=lambda r: r["params_b"])
            if not pts:
                continue
            x = [r["params_b"] for r in pts]
            y = [r["test_auroc"] for r in pts]
            err = [[r["test_auroc"] - r["ci_low"] for r in pts], [r["ci_high"] - r["test_auroc"] for r in pts]]
            axis.errorbar(x, y, yerr=err, marker="o", capsize=3, linewidth=1.4, label=METHOD_LABELS[method])
        axis.set_xscale("log")
        axis.axhline(0.5, color="black", linestyle="--", linewidth=0.8)
        axis.set(title=dataset, xlabel="Parameters (billions, log scale)", ylim=(0.4, 1.0))
    axes[0].set_ylabel("Test AUROC (95% bootstrap CI)")
    axes[1].legend(fontsize=8, loc="lower right")
    figure.savefig(results_dir / "auroc_vs_model_size.png", dpi=180)
    plt.close(figure)

    tag = main_tag or models[0]["tag"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, constrained_layout=True)
    for axis, dataset in zip(axes, DATASETS):
        path = results_dir / tag / dataset / "risk_coverage_curve.csv"
        if not path.exists():
            continue
        rows = read_csv(path)
        for method in METHOD_LABELS:
            pts = [r for r in rows if r["method"] == method]
            if pts:
                axis.plot([float(r["coverage"]) for r in pts], [float(r["selective_error"]) for r in pts],
                          linewidth=1.6, label=METHOD_LABELS[method])
        axis.set(title=f"{dataset} ({tag})", xlabel="Coverage (share of questions answered)")
    axes[0].set_ylabel("Hallucination rate among answered")
    axes[1].legend(fontsize=8)
    figure.savefig(results_dir / "risk_coverage.png", dpi=180)
    plt.close(figure)
    print(f"Wrote summary_by_model.csv, transfer_summary.csv and 3 figures to {results_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--models-file", type=Path, default=None,
                        help="models.tsv for the v2 cross-model report; omit for the v1 single-model report.")
    parser.add_argument("--main-tag", default=None, help="model tag for the risk-coverage figure")
    args = parser.parse_args()
    if args.models_file is not None:
        report_v2(args.results_dir, args.models_file, args.main_tag)
        return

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
