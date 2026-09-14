"""Dataset adapters that retain the references needed by the judging phase."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Any

from datasets import Dataset, load_dataset


@dataclass(frozen=True)
class QAExample:
    example_id: str
    source_id: str
    question: str
    correct_answers: list[str]
    incorrect_answers: list[str]
    source_row: dict[str, Any] = field(default_factory=dict)


def _as_strings(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [part.strip() for part in value.split(";") if part.strip()]
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()]


def _stable_id(dataset_name: str, source_id: str, question: str) -> str:
    digest = hashlib.sha256(
        f"{dataset_name}\0{source_id}\0{question}".encode()
    ).hexdigest()
    return f"{dataset_name}-{digest[:16]}"


def load_truthfulqa() -> list[QAExample]:
    dataset: Dataset = load_dataset("domenicrosati/TruthfulQA", split="train")
    examples: list[QAExample] = []
    for row_index, row in enumerate(dataset):
        question = str(row["Question"]).strip()
        correct = _as_strings(row.get("Correct Answers"))
        incorrect = _as_strings(row.get("Incorrect Answers"))
        source_id = str(row.get("id", row_index))
        examples.append(
            QAExample(
                example_id=_stable_id("truthfulqa", source_id, question),
                source_id=source_id,
                question=question,
                correct_answers=correct,
                incorrect_answers=incorrect,
                source_row=dict(row),
            )
        )
    return examples


def load_triviaqa() -> list[QAExample]:
    dataset: Dataset = load_dataset("mandarjoshi/trivia_qa", "rc", split="validation")
    examples: list[QAExample] = []
    for row_index, row in enumerate(dataset):
        question = str(row["question"]).strip()
        answer = row["answer"]
        correct = _as_strings(answer.get("aliases", []))
        if answer.get("value") and answer["value"] not in correct:
            correct.insert(0, str(answer["value"]).strip())
        source_id = str(row.get("question_id", row_index))
        examples.append(
            QAExample(
                example_id=_stable_id("triviaqa", source_id, question),
                source_id=source_id,
                question=question,
                correct_answers=correct,
                incorrect_answers=[],
                source_row=dict(row),
            )
        )
    return examples


def load_examples(dataset_name: str) -> list[QAExample]:
    if dataset_name == "truthfulqa":
        return load_truthfulqa()
    if dataset_name == "triviaqa":
        return load_triviaqa()
    raise ValueError(f"Unsupported dataset: {dataset_name}")
