#!/usr/bin/env python3
"""Measure how much effective rank is purchased by each Fourier width K."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from kronecker_fourier.audit import exact_collision_groups, spectral_rank_statistics
from kronecker_fourier.embeddings import CollisionSafeFourierEmbedding
from kronecker_fourier.stress import load_frequency_words


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--words", type=int, default=2000)
    parser.add_argument("--language", default="en")
    parser.add_argument("--word-list")
    parser.add_argument(
        "--frequencies", nargs="+", type=int, default=[8, 16, 32, 64, 128, 256]
    )
    parser.add_argument("--fingerprint-bits", type=int, default=64)
    parser.add_argument("--pos-dim", type=int, default=32)
    parser.add_argument("--recurrence-bound", type=int, default=10000)
    parser.add_argument("--output", default="results/rank_sweep.json")
    return parser.parse_args()


def rank_report(table: torch.Tensor, vocabulary_size: int) -> dict[str, object]:
    statistics = spectral_rank_statistics(table)
    ceiling = min(vocabulary_size, table.size(1))
    return {
        "dimension": table.size(1),
        **statistics,
        "rank_ceiling": ceiling,
        "effective_rank_fraction_of_ceiling": statistics["effective_rank"]
        / max(ceiling, 1),
    }


def main() -> None:
    args = parse_args()
    words, source = load_frequency_words(
        args.words, language=args.language, word_list_path=args.word_list
    )
    results = []
    for frequencies in args.frequencies:
        started = time.perf_counter()
        embedding = CollisionSafeFourierEmbedding(
            words,
            d_model=64,
            reference_pos_dim=args.pos_dim,
            n_frequencies=frequencies,
            fingerprint_bits=args.fingerprint_bits,
        )
        local = embedding.local_code_table_snapshot()
        combined = embedding.code_table
        offsets = torch.arange(1, args.recurrence_bound + 1)
        recurrence = embedding.position_kernel(offsets)
        maximum, index = recurrence.max(dim=0)
        result = {
            "n_frequencies": frequencies,
            "projection_parameters": embedding.input_parameter_count,
            "local_lane": rank_report(local, len(words)),
            "combined_code": rank_report(combined, len(words)),
            "combined_float32_collision_groups": len(
                exact_collision_groups(combined, words, torch.float32)
            ),
            "maximum_kernel_recurrence": float(maximum),
            "maximum_kernel_recurrence_offset": int(offsets[index]),
            "minimum_recurrence_gap": 1.0 - float(maximum),
            "elapsed_seconds": time.perf_counter() - started,
        }
        results.append(result)
        print(
            f"K={frequencies:3d} local_erank={result['local_lane']['effective_rank']:.2f} "
            f"combined_erank={result['combined_code']['effective_rank']:.2f}",
            flush=True,
        )

    report = {
        "claim": (
            "Effective rank is measured for the Fourier locality lane separately "
            "from the fingerprint-augmented code so identity features cannot mask "
            "the compression curve."
        ),
        "config": vars(args),
        "vocabulary": {"source": source, "size": len(words)},
        "sweep": results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
