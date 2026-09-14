"""Durable, alignment-safe storage for a generation run."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


class RunStore:
    def __init__(
        self, output_dir: Path, *, n_examples: int, n_layers: int, hidden_size: int
    ) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.records_path = output_dir / "records.jsonl"
        self.manifest_path = output_dir / "manifest.json"
        self.done_path = output_dir / "completed_indices.npy"
        self.shape = (n_examples, n_layers, hidden_size)
        self.pre_path = output_dir / "pre_generation.npy"
        self.post_path = output_dir / "post_generation.npy"

        if self.manifest_path.exists():
            manifest = json.loads(self.manifest_path.read_text())
            if tuple(manifest["activation_shape"]) != self.shape:
                raise ValueError(
                    f"Existing run has shape {manifest['activation_shape']}, requested {self.shape}. "
                    "Use a different output directory."
                )
        else:
            self.manifest_path.write_text(
                json.dumps({"activation_shape": self.shape}, indent=2) + "\n"
            )

        mode = "r+" if self.pre_path.exists() else "w+"
        self.pre = np.lib.format.open_memmap(
            self.pre_path, mode=mode, dtype=np.float16, shape=self.shape
        )
        self.post = np.lib.format.open_memmap(
            self.post_path, mode=mode, dtype=np.float16, shape=self.shape
        )
        self.completed = (
            np.load(self.done_path)
            if self.done_path.exists()
            else np.zeros(n_examples, dtype=bool)
        )
        if self.completed.shape != (n_examples,):
            raise ValueError(
                "Existing completed-index file does not match this run's sample count."
            )

        if self.records_path.exists():
            with self.records_path.open(encoding="utf-8") as handle:
                for line in handle:
                    try:
                        row_index = int(json.loads(line)["row_index"])
                    except (ValueError, KeyError, json.JSONDecodeError):
                        continue
                    if 0 <= row_index < n_examples:
                        self.completed[row_index] = True
            np.save(self.done_path, self.completed)

    def is_complete(self, row_index: int) -> bool:
        return bool(self.completed[row_index])

    def write(
        self, row_index: int, pre: np.ndarray, post: np.ndarray, record: dict[str, Any]
    ) -> None:
        if pre.shape != self.shape[1:] or post.shape != self.shape[1:]:
            raise ValueError(
                f"Expected activation shape {self.shape[1:]}, got {pre.shape} and {post.shape}"
            )
        self.pre[row_index] = pre.astype(np.float16, copy=False)
        self.post[row_index] = post.astype(np.float16, copy=False)
        self.pre.flush()
        self.post.flush()
        with self.records_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
        self.completed[row_index] = True
        np.save(self.done_path, self.completed)

    def update_manifest(self, **fields: Any) -> None:
        manifest = json.loads(self.manifest_path.read_text())
        manifest.update(fields)
        self.manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
        )

    def export_csv(self) -> Path:
        """Create a convenient flat view while JSONL remains the lossless source."""
        rows_by_index: dict[int, dict[str, Any]] = {}
        if self.records_path.exists():
            with self.records_path.open(encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    rows_by_index[int(row["row_index"])] = row
        rows = [rows_by_index[index] for index in sorted(rows_by_index)]
        csv_path = self.output_dir / "records.csv"
        if not rows:
            return csv_path

    
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                flat_row = {
                    key: (
                        json.dumps(value, ensure_ascii=False)
                        if isinstance(value, (list, dict))
                        else value
                    )
                    for key, value in row.items()
                }
                writer.writerow(flat_row)
        return csv_path
