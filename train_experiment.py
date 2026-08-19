#!/usr/bin/env python3
"""Train dense, Kronecker, and real-Fourier tiny Transformers.

This is a pedagogical controlled experiment, not a reproduction of the paper's
2.5B-token language-model result. All three variants use the same Transformer
body and the same training batches; only the input embedding changes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
from torch import Tensor, nn

from kronecker_fourier.data import (
    ROOTS,
    Example,
    build_examples,
    build_vocabulary,
    tensorize,
)
from kronecker_fourier.embeddings import (
    CollisionSafeFourierEmbedding,
    DenseTokenEmbedding,
    KroneckerTokenEmbedding,
    RealFourierBindingEmbedding,
)
from kronecker_fourier.model import TinyDecoderClassifier


def surface_codec_hash(surfaces: Sequence[str]) -> str:
    """Hash the ordered token surfaces that define token-ID-to-byte mapping."""

    digest = hashlib.sha256()
    for surface in surfaces:
        raw = surface.encode("utf-8")
        digest.update(len(raw).to_bytes(8, byteorder="little"))
        digest.update(raw)
    return digest.hexdigest()


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(
    model: nn.Module,
    x: Tensor,
    y: Tensor,
    examples: Sequence[Example],
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    predictions = model(x.to(device)).argmax(dim=-1).cpu()
    correct = predictions.eq(y)
    grouped: Dict[str, List[bool]] = defaultdict(list)
    for is_correct, example in zip(correct.tolist(), examples):
        grouped[example.kind].append(is_correct)
    result = {"overall": float(correct.float().mean())}
    result.update(
        {kind: sum(values) / len(values) for kind, values in sorted(grouped.items())}
    )
    return result


def build_embedding(
    name: str,
    surfaces: Sequence[str],
    d_model: int,
    pos_dim: int,
    n_frequencies: int,
    fingerprint_bits: int = 64,
    fingerprint_scale: float = 0.15,
    length_scale: float = 0.10,
    mlp_hidden: int = 0,
) -> nn.Module:
    if name == "dense":
        return DenseTokenEmbedding(surfaces, d_model)
    if name == "kronecker":
        return KroneckerTokenEmbedding(surfaces, d_model, pos_dim=pos_dim)
    if name in {"fourier_full", "fourier_low", "fourier_mixed"}:
        spectrum = name.removeprefix("fourier_")
        return RealFourierBindingEmbedding(
            surfaces,
            d_model,
            pos_dim=pos_dim,
            n_frequencies=n_frequencies,
            spectrum=spectrum,
        )
    if name in {
        "fourier_v2_fixed",
        "fourier_v2_learned",
        "fourier_v2_learned_mlp",
    }:
        return CollisionSafeFourierEmbedding(
            surfaces,
            d_model,
            reference_pos_dim=pos_dim,
            n_frequencies=n_frequencies,
            fingerprint_bits=fingerprint_bits,
            fingerprint_scale=fingerprint_scale,
            length_scale=length_scale,
            learnable_spectrum=name in {
                "fourier_v2_learned",
                "fourier_v2_learned_mlp",
            },
            residual_mlp_hidden=(
                (mlp_hidden if mlp_hidden > 0 else 2 * d_model)
                if name.endswith("_mlp")
                else 0
            ),
        )
    raise ValueError(f"unknown embedding: {name}")


def build_training_only_triplets(
    surfaces: Sequence[str], device: torch.device
) -> Tensor:
    """Create anchor/related/hard-negative IDs without using held-out labels."""

    token_to_id = {surface: index for index, surface in enumerate(surfaces)}

    def bag_similarity(left: str, right: str) -> float:
        a, b = Counter(left), Counter(right)
        overlap = sum((a & b).values())
        union = sum((a | b).values())
        return overlap / max(union, 1)

    triplets = []
    for root in ROOTS:
        negative = max(
            (candidate for candidate in ROOTS if candidate != root),
            key=lambda candidate: (bag_similarity(root, candidate), candidate),
        )
        for positive in (root + "s", root + "ing"):
            triplets.append(
                (token_to_id[root], token_to_id[positive], token_to_id[negative])
            )
    return torch.tensor(triplets, dtype=torch.long, device=device)


def contrastive_margin_loss(
    embedding: nn.Module, triplets: Tensor, margin: float
) -> Tensor:
    vectors = embedding(triplets)
    anchors, positives, negatives = vectors[:, 0], vectors[:, 1], vectors[:, 2]
    positive_similarity = torch.nn.functional.cosine_similarity(anchors, positives)
    negative_similarity = torch.nn.functional.cosine_similarity(anchors, negatives)
    return torch.relu(margin + negative_similarity - positive_similarity).mean()


def train_one(
    name: str,
    surfaces: Sequence[str],
    train_x: Tensor,
    train_y: Tensor,
    train_examples: Sequence[Example],
    test_x: Tensor,
    test_y: Tensor,
    test_examples: Sequence[Example],
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[Dict[str, object], nn.Module]:
    # A model-specific embedding seed, followed by a common body seed. This
    # makes Transformer-body initialization identical across variants.
    seed_offsets = {
        "dense": 1,
        "kronecker": 2,
        "fourier_full": 3,
        "fourier_low": 4,
        "fourier_mixed": 5,
        "fourier_v2_fixed": 6,
        "fourier_v2_learned": 7,
        "fourier_v2_learned_mlp": 8,
    }
    torch.manual_seed(args.seed + seed_offsets[name])
    embedding = build_embedding(
        name,
        surfaces,
        args.d_model,
        args.pos_dim,
        args.n_frequencies,
        args.fingerprint_bits,
        args.fingerprint_scale,
        args.length_scale,
        args.mlp_hidden,
    )
    input_params = sum(p.numel() for p in embedding.parameters())

    torch.manual_seed(args.seed + 1000)
    model = TinyDecoderClassifier(
        embedding,
        d_model=args.d_model,
        n_classes=len(ROOTS),
        n_layers=args.layers,
        n_heads=args.heads,
        dropout=0.0,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    loss_function = nn.CrossEntropyLoss()
    batch_generator = torch.Generator(device="cpu").manual_seed(args.seed + 2000)
    triplets = build_training_only_triplets(surfaces, device)

    curve = []
    started = time.perf_counter()
    model.train()
    for step in range(1, args.steps + 1):
        indices = torch.randint(
            0,
            train_x.size(0),
            (args.batch_size,),
            generator=batch_generator,
        )
        batch_x = train_x[indices].to(device)
        batch_y = train_y[indices].to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch_x)
        task_loss = loss_function(logits, batch_y)
        spectrum_loss = torch.zeros((), device=device)
        if (
            isinstance(embedding, CollisionSafeFourierEmbedding)
            and embedding.learnable_spectrum
        ):
            spectrum_loss = embedding.regularization_loss()
        contrastive_loss = torch.zeros((), device=device)
        if name == "fourier_v2_learned_mlp":
            contrastive_loss = contrastive_margin_loss(
                embedding, triplets, args.contrastive_margin
            )
        loss = (
            task_loss
            + args.spectrum_regularization_weight * spectrum_loss
            + args.contrastive_weight * contrastive_loss
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            train_metrics = evaluate(
                model, train_x, train_y, train_examples, device
            )
            test_metrics = evaluate(model, test_x, test_y, test_examples, device)
            point = {
                "step": step,
                "loss": float(loss.detach().cpu()),
                "task_loss": float(task_loss.detach().cpu()),
                "spectrum_regularization": float(spectrum_loss.detach().cpu()),
                "contrastive_loss": float(contrastive_loss.detach().cpu()),
                "train_accuracy": train_metrics["overall"],
                "test_accuracy": test_metrics["overall"],
            }
            curve.append(point)
            print(
                f"{name:14s} step={step:4d} loss={point['loss']:.4f} "
                f"train={point['train_accuracy']:.3f} test={point['test_accuracy']:.3f}",
                flush=True,
            )
            model.train()

    elapsed = time.perf_counter() - started
    train_metrics = evaluate(model, train_x, train_y, train_examples, device)
    test_metrics = evaluate(model, test_x, test_y, test_examples, device)
    result: Dict[str, object] = {
        "embedding": name,
        "code_dim": int(getattr(embedding, "code_dim")),
        "input_trainable_parameters": input_params,
        "total_trainable_parameters": sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        "elapsed_seconds": elapsed,
        "train_accuracy": train_metrics,
        "test_accuracy": test_metrics,
        "curve": curve,
    }
    if isinstance(embedding, CollisionSafeFourierEmbedding):
        result["byte_codebook_coherence"] = float(
            embedding.byte_codebook_coherence().detach().cpu()
        )
        result["position_kernel_0_to_8"] = (
            embedding.position_kernel(torch.arange(9, device=device))
            .detach()
            .cpu()
            .tolist()
        )
        result["frequency_max_absolute_shift"] = float(
            (embedding.frequencies - embedding.base_frequencies)
            .abs()
            .max()
            .detach()
            .cpu()
        )
        result["embedding_policy"] = {
            "type": "collision_safe_fourier_v2",
            "reference_pos_dim": embedding.reference_pos_dim,
            "n_frequencies": embedding.n_frequencies,
            "fingerprint_bits": embedding.fingerprint_bits,
            "fingerprint_seed": embedding.fingerprint_seed,
            "fingerprint_seed_attempts": embedding.fingerprint_seed_attempts,
            "fingerprint_seed_offset": embedding.fingerprint_seed_offset,
            "fingerprint_scale": embedding.fingerprint_scale,
            "length_scale": embedding.length_scale,
            "max_byte_length_observed": embedding.max_byte_length,
            "projection_trainable": embedding.projection.weight.requires_grad,
            "spectrum_trainable": embedding.frequency_delta is not None,
            "residual_mlp_hidden": embedding.residual_mlp_hidden,
            "surface_codec_sha256": surface_codec_hash(surfaces),
        }
    return result, model


def embedding_diagnostics(
    surfaces: Sequence[str], pos_dim: int, n_frequencies: int
) -> Dict[str, object]:
    diagnostic_surfaces = list(surfaces) + [
        "cat",
        "act",
        "network",
        "netxwork",
        "angel",
        "glean",
    ]
    kron = KroneckerTokenEmbedding(diagnostic_surfaces, 8, pos_dim=pos_dim)
    fourier = {
        spectrum: RealFourierBindingEmbedding(
            diagnostic_surfaces,
            8,
            pos_dim=pos_dim,
            n_frequencies=n_frequencies,
            spectrum=spectrum,
        )
        for spectrum in ("full", "low", "mixed")
    }
    fourier_v2 = CollisionSafeFourierEmbedding(
        diagnostic_surfaces,
        8,
        reference_pos_dim=pos_dim,
        n_frequencies=n_frequencies,
    )

    def cosine(table: Tensor, left: int, right: int) -> float:
        return float(torch.nn.functional.cosine_similarity(
            table[left].unsqueeze(0), table[right].unsqueeze(0)
        ))

    extra_start = len(surfaces)
    pair_ids = {
        "cat_act": (extra_start, extra_start + 1),
        "network_insertion": (extra_start + 2, extra_start + 3),
        "angel_glean": (extra_start + 4, extra_start + 5),
    }
    offsets = torch.arange(0, min(9, pos_dim), dtype=torch.float32)
    return {
        "pair_cosines": {
            pair_name: {
                "kronecker": cosine(kron.code_table, left, right),
                **{
                    f"fourier_{spectrum}": cosine(
                        embedding.code_table, left, right
                    )
                    for spectrum, embedding in fourier.items()
                },
                "fourier_v2_fixed": cosine(fourier_v2.code_table, left, right),
            }
            for pair_name, (left, right) in pair_ids.items()
        },
        "position_kernel": {
            "offsets": offsets.int().tolist(),
            **{
                spectrum: embedding.position_kernel(offsets).tolist()
                for spectrum, embedding in fourier.items()
            },
            "v2_fixed": fourier_v2.position_kernel(offsets).tolist(),
        },
        "v2_byte_codebook_coherence": float(
            fourier_v2.byte_codebook_coherence()
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--pos-dim", type=int, default=16)
    parser.add_argument("--n-frequencies", type=int, default=64)
    parser.add_argument("--fingerprint-bits", type=int, default=64)
    parser.add_argument("--fingerprint-scale", type=float, default=0.15)
    parser.add_argument("--length-scale", type=float, default=0.10)
    parser.add_argument("--mlp-hidden", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--spectrum-regularization-weight", type=float, default=0.02)
    parser.add_argument("--contrastive-weight", type=float, default=0.05)
    parser.add_argument("--contrastive-margin", type=float, default=0.15)
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "dense",
            "kronecker",
            "fourier_full",
            "fourier_low",
            "fourier_mixed",
            "fourier_v2_fixed",
            "fourier_v2_learned",
            "fourier_v2_learned_mlp",
        ],
        choices=[
            "dense",
            "kronecker",
            "fourier_full",
            "fourier_low",
            "fourier_mixed",
            "fourier_v2_fixed",
            "fourier_v2_learned",
            "fourier_v2_learned_mlp",
        ],
    )
    parser.add_argument("--output", default="results/toy_results.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    print(f"device={device} torch={torch.__version__}")

    train_examples, test_examples = build_examples()
    surfaces, token_to_id = build_vocabulary([*train_examples, *test_examples])
    train_x, train_y = tensorize(train_examples, token_to_id)
    test_x, test_y = tensorize(test_examples, token_to_id)

    results = []
    for name in args.models:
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
        results.append(result)

    report = {
        "warning": (
            "Pedagogical synthetic next-token classification experiment; "
            "not evidence of full language-model quality."
        ),
        "config": vars(args),
        "dataset": {
            "vocabulary_size": len(surfaces),
            "train_examples": len(train_examples),
            "test_examples": len(test_examples),
            "families": len(ROOTS),
            "surface_codec_sha256": surface_codec_hash(surfaces),
        },
        "diagnostics": embedding_diagnostics(
            surfaces, args.pos_dim, args.n_frequencies
        ),
        "models": results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
