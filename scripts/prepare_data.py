#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Prepare facebook/factual_reasoning data for fairseq2 SFT, DPO, and GRPO."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable


DEFAULT_PROMPT_COLUMNS = ("prompt", "src", "question", "instruction", "input")
DEFAULT_RESPONSE_COLUMNS = ("response", "tgt", "answer", "chosen", "completion", "output")
DEFAULT_CHOSEN_COLUMNS = ("chosen", "tgt_chosen", "response", "answer", "completion", "tgt")
DEFAULT_REJECTED_COLUMNS = ("rejected", "tgt_rejected", "negative", "bad_response")
DEFAULT_QUESTION_COLUMNS = ("question", "prompt", "src", "instruction", "input")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="facebook/factual_reasoning")
    parser.add_argument("--output-dir", default="data", type=Path)
    parser.add_argument("--sft-split", default="sft", help="Split to use for SFT data.")
    parser.add_argument("--dpo-split", default="dpo", help="Split to use for DPO data.")
    parser.add_argument("--grpo-split", default="dpo", help="Split to use for GRPO prompt data.")
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--smoke-examples", type=int, default=10)
    parser.add_argument("--prompt-column", default=None)
    parser.add_argument("--response-column", default=None)
    parser.add_argument("--chosen-column", default=None)
    parser.add_argument("--rejected-column", default=None)
    parser.add_argument("--question-column", default=None)
    return parser.parse_args()


def select_column(
    columns: list[str], explicit: str | None, candidates: tuple[str, ...], role: str
) -> str:
    if explicit is not None:
        if explicit not in columns:
            raise ValueError(
                f"Requested {role} column '{explicit}' is not in dataset columns: {columns}"
            )
        return explicit

    for candidate in candidates:
        if candidate in columns:
            return candidate

    raise ValueError(
        f"Could not infer {role} column from dataset columns {columns}. "
        f"Pass --{role}-column explicitly."
    )


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def iter_examples(rows: Iterable[dict[str, Any]], max_examples: int | None):
    for idx, row in enumerate(rows):
        if max_examples is not None and idx >= max_examples:
            break
        yield row


def write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_single_split(dataset_name: str, split: str) -> list[dict[str, Any]]:
    """Load raw JSONL to avoid the Hugging Face builder's cross-split schema cast."""
    from huggingface_hub import hf_hub_download

    filename = f"{split}/train.jsonl"
    try:
        path = hf_hub_download(repo_id=dataset_name, repo_type="dataset", filename=filename)
    except Exception as ex:
        raise RuntimeError(
            f"Failed to download '{filename}' from dataset repo '{dataset_name}'."
        ) from ex

    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as ex:
                raise ValueError(f"Invalid JSON in {filename}:{line_number}") from ex
    return rows


def get_columns(rows: list[dict[str, Any]], split_name: str) -> list[str]:
    if not rows:
        raise ValueError(f"No rows were loaded for split '{split_name}'")
    return list(rows[0].keys())


def build_sft_rows(data: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, str]]:
    columns = get_columns(data, args.sft_split)
    prompt_col = select_column(columns, args.prompt_column, DEFAULT_PROMPT_COLUMNS, "prompt")
    response_col = select_column(
        columns, args.response_column, DEFAULT_RESPONSE_COLUMNS, "response"
    )

    sft_rows: list[dict[str, str]] = []
    for row in iter_examples(data, args.max_examples):
        sft_rows.append(
            {"src": clean_text(row[prompt_col]), "tgt": clean_text(row[response_col])}
        )

    if not sft_rows:
        raise ValueError("No SFT rows were loaded")
    return sft_rows


def build_dpo_rows(data: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, str]]:
    columns = get_columns(data, args.dpo_split)
    prompt_col = select_column(columns, args.prompt_column, DEFAULT_PROMPT_COLUMNS, "prompt")
    chosen_col = select_column(columns, args.chosen_column, DEFAULT_CHOSEN_COLUMNS, "chosen")
    rejected_col = select_column(
        columns, args.rejected_column, DEFAULT_REJECTED_COLUMNS, "rejected"
    )

    dpo_rows: list[dict[str, str]] = []
    for row in iter_examples(data, args.max_examples):
        dpo_rows.append(
            {
                "src": clean_text(row[prompt_col]),
                "tgt_chosen": clean_text(row[chosen_col]),
                "tgt_rejected": clean_text(row[rejected_col]),
            }
        )

    if not dpo_rows:
        raise ValueError("No DPO rows were loaded")
    return dpo_rows


def build_grpo_rows(data: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, str]]:
    columns = get_columns(data, args.grpo_split)
    prompt_col = select_column(columns, args.prompt_column, DEFAULT_PROMPT_COLUMNS, "prompt")
    question_col = select_column(
        columns, args.question_column, DEFAULT_QUESTION_COLUMNS, "question"
    )

    grpo_rows: list[dict[str, str]] = []
    for row in iter_examples(data, args.max_examples):
        grpo_rows.append(
            {"src": clean_text(row[prompt_col]), "question": clean_text(row[question_col])}
        )

    if not grpo_rows:
        raise ValueError("No GRPO rows were loaded")
    return grpo_rows


def main() -> None:
    try:
        import huggingface_hub  # noqa: F401
    except ImportError as ex:
        raise SystemExit(
            "Missing dependency 'huggingface_hub'. Install it in the factual_reasoning env "
            "before running this script, for example: pip install huggingface_hub"
        ) from ex

    args = parse_args()
    sft_data = load_single_split(args.dataset, args.sft_split)
    dpo_data = load_single_split(args.dataset, args.dpo_split)
    grpo_data = dpo_data if args.grpo_split == args.dpo_split else load_single_split(args.dataset, args.grpo_split)

    sft_rows = build_sft_rows(sft_data, args)
    dpo_rows = build_dpo_rows(dpo_data, args)
    grpo_rows = build_grpo_rows(grpo_data, args)

    output_dir = args.output_dir
    write_jsonl(output_dir / "sft" / "train.jsonl", sft_rows)
    write_jsonl(output_dir / "dpo" / "train.jsonl", dpo_rows)
    write_jsonl(output_dir / "grpo" / "train.jsonl", grpo_rows)

    write_jsonl(
        output_dir / "sft" / "smoke_train.jsonl",
        sft_rows[: min(args.smoke_examples, len(sft_rows))],
    )
    write_jsonl(
        output_dir / "dpo" / "smoke_train.jsonl",
        dpo_rows[: min(args.smoke_examples, len(dpo_rows))],
    )
    write_jsonl(
        output_dir / "grpo" / "smoke_train.jsonl",
        grpo_rows[: min(args.smoke_examples, len(grpo_rows))],
    )

    print(f"Wrote {len(sft_rows)} SFT examples from split '{args.sft_split}'")
    print(f"Wrote {len(dpo_rows)} DPO examples from split '{args.dpo_split}'")
    print(f"Wrote {len(grpo_rows)} GRPO prompt examples from split '{args.grpo_split}'")


if __name__ == "__main__":
    main()
