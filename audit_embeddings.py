#!/usr/bin/env python3
"""Audit the complete supplied vocabulary for fixed-code collisions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import List

from kronecker_fourier.audit import audit_code_table
from kronecker_fourier.data import build_examples, build_vocabulary
from kronecker_fourier.embeddings import (
    CollisionSafeFourierEmbedding,
    KroneckerTokenEmbedding,
    RealFourierBindingEmbedding,
)


def load_surfaces(path: str | None) -> List[str]:
    if path is None:
        train, test = build_examples()
        surfaces, _ = build_vocabulary([*train, *test])
        # Deliberately expose the prefix-collision failure that an ASCII-only
        # toy vocabulary would hide.
        surfaces.extend(("क" * 11 + "अ", "क" * 11 + "इ"))
        return surfaces
    source = Path(path)
    text = source.read_text(encoding="utf-8")
    if source.suffix.lower() == ".json":
        values = json.loads(text)
        if not isinstance(values, list) or not all(isinstance(x, str) for x in values):
            raise ValueError("JSON vocabulary must be an array of strings")
        return values
    return text.splitlines()


def surface_codec_hash(surfaces: List[str]) -> str:
    digest = hashlib.sha256()
    for surface in surfaces:
        raw = surface.encode("utf-8")
        digest.update(len(raw).to_bytes(8, byteorder="little"))
        digest.update(raw)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab", help="JSON string array or one-token-per-line UTF-8 file")
    parser.add_argument("--pos-dim", type=int, default=32)
    parser.add_argument("--n-frequencies", type=int, default=64)
    parser.add_argument("--fingerprint-bits", type=int, default=64)
    parser.add_argument("--pairwise-limit", type=int, default=5000)
    parser.add_argument("--output", default="results/collision_audit.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    surfaces = load_surfaces(args.vocab)
    encoders = {
        "kronecker": KroneckerTokenEmbedding(
            surfaces, 8, pos_dim=args.pos_dim
        ),
        "original_fourier_mixed": RealFourierBindingEmbedding(
            surfaces,
            8,
            pos_dim=args.pos_dim,
            n_frequencies=args.n_frequencies,
            spectrum="mixed",
        ),
        "collision_safe_fourier_v2": CollisionSafeFourierEmbedding(
            surfaces,
            8,
            reference_pos_dim=args.pos_dim,
            n_frequencies=args.n_frequencies,
            fingerprint_bits=args.fingerprint_bits,
        ),
    }
    audits = [
        audit_code_table(
            encoder.code_table,
            surfaces,
            name=name,
            pairwise_limit=args.pairwise_limit,
        )
        for name, encoder in encoders.items()
    ]
    report = {
        "claim_scope": (
            "Exact-collision counts cover every supplied vocabulary entry at each "
            "listed dtype. They do not prove injectivity for all possible strings."
        ),
        "source": args.vocab or "built-in toy vocabulary plus two long Devanagari probes",
        "surface_codec_sha256": surface_codec_hash(surfaces),
        "v2_codec": {
            "reference_pos_dim": args.pos_dim,
            "n_frequencies": args.n_frequencies,
            "fingerprint_bits": args.fingerprint_bits,
            "fingerprint_seed": encoders[
                "collision_safe_fourier_v2"
            ].fingerprint_seed,
            "fingerprint_seed_attempts": encoders[
                "collision_safe_fourier_v2"
            ].fingerprint_seed_attempts,
            "fingerprint_seed_offset": encoders[
                "collision_safe_fourier_v2"
            ].fingerprint_seed_offset,
            "byte_codebook_coherence": float(
                encoders["collision_safe_fourier_v2"].byte_codebook_coherence()
            ),
        },
        "audits": audits,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for audit in audits:
        counts = audit["exact_collision_group_count"]
        print(f"{audit['name']:27s} dim={audit['code_dim']:4d} collisions={counts}")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
