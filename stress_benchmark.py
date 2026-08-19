#!/usr/bin/env python3
"""Real-word stress test for order sensitivity, locality, and collisions."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Set, Tuple

import torch
from torch import Tensor

from kronecker_fourier.audit import (
    exact_collision_groups,
    streaming_cosine_histogram,
)
from kronecker_fourier.embeddings import (
    CollisionSafeFourierEmbedding,
    RealFourierBindingEmbedding,
)
from kronecker_fourier.stress import (
    build_real_edit_pairs,
    histogram_for_pairs,
    load_frequency_words,
    precision_recall_from_histograms,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--words", type=int, default=5000)
    parser.add_argument("--language", default="en")
    parser.add_argument("--word-list")
    parser.add_argument("--pos-dim", type=int, default=32)
    parser.add_argument("--n-frequencies", type=int, default=64)
    parser.add_argument("--bins", type=int, default=200)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--output", default="results/stress_benchmark.json")
    return parser.parse_args()


def collision_counts(table: Tensor, surfaces: list[str]) -> Dict[str, int]:
    return {
        "float32": len(exact_collision_groups(table, surfaces, torch.float32)),
        "float16": len(exact_collision_groups(table, surfaces, torch.float16)),
        "bfloat16": len(exact_collision_groups(table, surfaces, torch.bfloat16)),
    }


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    words, source = load_frequency_words(
        args.words, language=args.language, word_list_path=args.word_list
    )
    edit_pairs = build_real_edit_pairs(words)
    locality_pairs: Set[Tuple[int, int]] = (
        edit_pairs["substitution"] | edit_pairs["insertion_deletion"]
    )

    tables: Dict[str, Tensor] = {}
    construction_seconds: Dict[str, float] = {}
    for spectrum in ("full", "low", "mixed"):
        before = time.perf_counter()
        embedding = RealFourierBindingEmbedding(
            words,
            d_model=8,
            pos_dim=args.pos_dim,
            n_frequencies=args.n_frequencies,
            spectrum=spectrum,
        )
        tables[f"fourier_{spectrum}"] = embedding.code_table
        construction_seconds[f"fourier_{spectrum}"] = time.perf_counter() - before

    before = time.perf_counter()
    v2 = CollisionSafeFourierEmbedding(
        words,
        d_model=8,
        reference_pos_dim=args.pos_dim,
        n_frequencies=args.n_frequencies,
    )
    construction_seconds["fourier_v2"] = time.perf_counter() - before
    tables["fourier_v2_local"] = v2.local_code_table_snapshot()
    tables["fourier_v2_combined"] = v2.code_table

    model_reports = {}
    for name, table in tables.items():
        print(f"auditing {name} shape={tuple(table.shape)}", flush=True)
        histogram = streaming_cosine_histogram(
            table,
            words,
            bins=args.bins,
            block_size=args.block_size,
        )
        category_reports = {
            category: histogram_for_pairs(table, pairs, args.bins)
            for category, pairs in edit_pairs.items()
        }
        positive_counts = torch.tensor(
            histogram_for_pairs(table, locality_pairs, args.bins)["counts"]
        )
        model_reports[name] = {
            "code_dim": table.size(1),
            "exact_collision_group_count": collision_counts(table, words),
            "all_pair_cosines": histogram,
            "real_word_pair_cosines": category_reports,
            "locality_precision_recall": precision_recall_from_histograms(
                histogram["counts"], positive_counts.tolist()
            ),
        }

    report = {
        "warning": (
            "Geometry stress test over real frequency-list words. Edit-neighbor "
            "labels measure spelling locality, not semantic equivalence."
        ),
        "config": vars(args),
        "vocabulary": {
            "source": source,
            "size": len(words),
            "minimum_length": min(map(len, words)),
            "maximum_length": max(map(len, words)),
        },
        "real_word_pair_counts": {
            category: len(pairs) for category, pairs in edit_pairs.items()
        },
        "construction_seconds": construction_seconds,
        "v2_fingerprint_seed_search": {
            "requested_seed": 2027,
            "chosen_seed": v2.fingerprint_seed,
            "offset": v2.fingerprint_seed_offset,
            "attempts": v2.fingerprint_seed_attempts,
        },
        "models": model_reports,
        "elapsed_seconds": time.perf_counter() - started,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
