#!/usr/bin/env python3
"""Deterministic integration guard for typo-locality regression."""

from __future__ import annotations

import argparse
import json
from argparse import Namespace
from pathlib import Path

import torch

from kronecker_fourier.data import build_examples, build_vocabulary, tensorize
from train_experiment import choose_device, train_one


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default="results/regression_benchmark.json")
    return parser.parse_args()


def main() -> None:
    cli = parse_args()
    args = Namespace(
        steps=cli.steps,
        batch_size=64,
        learning_rate=2e-3,
        d_model=64,
        layers=2,
        heads=4,
        pos_dim=16,
        n_frequencies=64,
        fingerprint_bits=64,
        fingerprint_scale=0.15,
        length_scale=0.10,
        mlp_hidden=0,
        seed=42,
        log_every=cli.steps,
        spectrum_regularization_weight=0.02,
        contrastive_weight=0.05,
        contrastive_margin=0.15,
    )
    device = choose_device(cli.device)
    train_examples, test_examples = build_examples()
    surfaces, token_to_id = build_vocabulary([*train_examples, *test_examples])
    train_x, train_y = tensorize(train_examples, token_to_id)
    test_x, test_y = tensorize(test_examples, token_to_id)
    results = {}
    for name in ("fourier_mixed", "fourier_v2_fixed"):
        result, _ = train_one(
            name,
            surfaces,
            train_x,
            train_y,
            train_examples,
            test_x,
            test_y,
            test_examples,
            args,
            device,
        )
        results[name] = result

    scores = {
        name: result["test_accuracy"]["overall"] for name, result in results.items()
    }
    checks = {
        "mixed_floor_0_95": scores["fourier_mixed"] >= 0.95,
        "v2_fixed_floor_0_90": scores["fourier_v2_fixed"] >= 0.90,
        "v2_fixed_gap_from_mixed_at_most_0_12": (
            scores["fourier_mixed"] - scores["fourier_v2_fixed"] <= 0.12
        ),
    }
    report = {
        "contract": (
            "Fixed-seed CPU integration benchmark. Thresholds are broad guards "
            "against major locality regressions, not claims of model quality."
        ),
        "steps": cli.steps,
        "scores": scores,
        "checks": checks,
        "passed": all(checks.values()),
        "models": results,
    }
    output = Path(cli.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"scores": scores, "checks": checks}, indent=2))
    if not report["passed"]:
        raise SystemExit("regression benchmark failed")


if __name__ == "__main__":
    main()
