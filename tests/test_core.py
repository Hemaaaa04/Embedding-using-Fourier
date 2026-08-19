from __future__ import annotations

import unittest

import torch

from kronecker_fourier.audit import audit_code_table, streaming_cosine_histogram
from kronecker_fourier.embeddings import (
    CollisionSafeFourierEmbedding,
    KroneckerTokenEmbedding,
    RealFourierBindingEmbedding,
    additive_byte_bag,
    utf8_safe_truncate,
)
from kronecker_fourier.model import TinyDecoderClassifier
from kronecker_fourier.stress import build_real_edit_pairs


class EmbeddingTests(unittest.TestCase):
    def test_plain_addition_loses_order(self) -> None:
        self.assertTrue(torch.equal(additive_byte_bag("cat"), additive_byte_bag("act")))

    def test_kronecker_distinguishes_anagrams(self) -> None:
        embedding = KroneckerTokenEmbedding(["cat", "act"], d_model=8, pos_dim=8)
        self.assertFalse(torch.equal(embedding.code_table[0], embedding.code_table[1]))

    def test_fourier_binding_distinguishes_anagrams(self) -> None:
        embedding = RealFourierBindingEmbedding(
            ["cat", "act"], d_model=8, pos_dim=8, n_frequencies=32
        )
        self.assertFalse(torch.allclose(embedding.code_table[0], embedding.code_table[1]))

    def test_low_spectrum_has_neighbor_locality(self) -> None:
        embedding = RealFourierBindingEmbedding(
            ["a"],
            d_model=8,
            pos_dim=16,
            n_frequencies=64,
            spectrum="low",
        )
        kernel = embedding.position_kernel(torch.tensor([0, 1, 4]))
        self.assertAlmostEqual(float(kernel[0]), 1.0, places=6)
        self.assertGreater(float(kernel[1]), float(kernel[2]))

    def test_full_spectrum_is_delta_on_dft_grid(self) -> None:
        embedding = RealFourierBindingEmbedding(
            ["a"],
            d_model=8,
            pos_dim=16,
            n_frequencies=16,
            spectrum="full",
        )
        kernel = embedding.position_kernel(torch.arange(0, 8))
        self.assertAlmostEqual(float(kernel[0]), 1.0, places=6)
        self.assertLess(float(kernel[1:].abs().max()), 1e-5)

    def test_aperiodic_spectrum_has_no_short_exact_repeat(self) -> None:
        periodic = RealFourierBindingEmbedding(
            ["a"],
            d_model=8,
            pos_dim=16,
            n_frequencies=16,
            spectrum="full",
        )
        self.assertAlmostEqual(
            float(periodic.position_kernel(torch.tensor([16]))[0]), 1.0, places=5
        )

        aperiodic = CollisionSafeFourierEmbedding(
            ["a"], d_model=8, reference_pos_dim=16, n_frequencies=64
        )
        offsets = torch.arange(1, 4097)
        maximum_recurrence = aperiodic.position_kernel(offsets).max()
        self.assertLess(float(maximum_recurrence), 0.99)

    def test_utf8_safe_truncation_and_collision(self) -> None:
        left = "क" * 11 + "अ"
        right = "क" * 11 + "इ"
        left_prefix = utf8_safe_truncate(left.encode("utf-8"), 32)
        right_prefix = utf8_safe_truncate(right.encode("utf-8"), 32)
        self.assertEqual(len(left_prefix), 30)
        self.assertEqual(left_prefix, right_prefix)
        embedding = KroneckerTokenEmbedding([left, right], d_model=8, pos_dim=32)
        self.assertTrue(torch.equal(embedding.code_table[0], embedding.code_table[1]))

    def test_v2_uses_all_bytes_and_breaks_prefix_collision(self) -> None:
        left = "क" * 11 + "अ"
        right = "क" * 11 + "इ"
        embedding = CollisionSafeFourierEmbedding(
            [left, right], d_model=8, reference_pos_dim=32, n_frequencies=64
        )
        self.assertEqual(embedding.length_buffer.tolist(), [36, 36])
        self.assertEqual(embedding.max_byte_length, 36)
        self.assertFalse(torch.equal(embedding.code_table[0], embedding.code_table[1]))

    def test_v2_fingerprint_is_unique_on_distinct_vocabulary(self) -> None:
        surfaces = ["cat", "act", "", "क", "क" * 20]
        embedding = CollisionSafeFourierEmbedding(
            surfaces, d_model=8, n_frequencies=32, fingerprint_bits=32
        )
        rows = {
            row.contiguous().view(torch.uint8).numpy().tobytes()
            for row in embedding.fingerprint_table
        }
        self.assertEqual(len(rows), len(surfaces))

    def test_v2_byte_codebook_has_low_coherence(self) -> None:
        embedding = CollisionSafeFourierEmbedding(
            ["a"], d_model=8, n_frequencies=64
        )
        self.assertLess(float(embedding.byte_codebook_coherence()), 0.10)

    def test_v2_learned_spectrum_receives_gradient(self) -> None:
        embedding = CollisionSafeFourierEmbedding(
            ["cat", "act"],
            d_model=8,
            n_frequencies=32,
            learnable_spectrum=True,
        )
        loss = embedding(torch.tensor([0, 1])).square().mean()
        loss = loss + embedding.regularization_loss()
        loss.backward()
        self.assertIsNotNone(embedding.frequency_delta.grad)
        self.assertGreater(float(embedding.frequency_delta.grad.abs().sum()), 0.0)

    def test_v2_optional_mlp_shape(self) -> None:
        embedding = CollisionSafeFourierEmbedding(
            ["cat", "act"], d_model=8, n_frequencies=32, residual_mlp_hidden=16
        )
        self.assertEqual(tuple(embedding(torch.tensor([[0, 1]])).shape), (1, 2, 8))

    def test_streaming_histogram_scans_each_pair_once(self) -> None:
        table = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        report = streaming_cosine_histogram(
            table, ["a", "b", "c"], bins=20, block_size=2
        )
        self.assertEqual(report["total_distinct_surface_pairs"], 3)
        self.assertAlmostEqual(report["maximum_cosine"], 2 ** -0.5, places=5)

    def test_real_word_edit_pair_discovery(self) -> None:
        pairs = build_real_edit_pairs(["cat", "bat", "at", "act", "tac"])
        self.assertIn((0, 1), pairs["substitution"])
        self.assertIn((0, 2), pairs["insertion_deletion"])
        self.assertIn((0, 3), pairs["transposition"])
        self.assertIn((0, 4), pairs["anagram"])

    def test_audit_finds_prefix_collision_but_not_v2_collision(self) -> None:
        surfaces = ["क" * 11 + "अ", "क" * 11 + "इ"]
        kronecker = KroneckerTokenEmbedding(surfaces, d_model=8, pos_dim=32)
        v2 = CollisionSafeFourierEmbedding(
            surfaces, d_model=8, reference_pos_dim=32, n_frequencies=32
        )
        old_report = audit_code_table(
            kronecker.code_table, surfaces, name="kronecker"
        )
        new_report = audit_code_table(v2.code_table, surfaces, name="v2")
        self.assertEqual(old_report["exact_collision_group_count"]["float32"], 1)
        self.assertEqual(new_report["exact_collision_group_count"]["float32"], 0)

    def test_tiny_transformer_shape(self) -> None:
        embedding = RealFourierBindingEmbedding(
            ["<bos>", "classify", "network"],
            d_model=32,
            pos_dim=16,
            n_frequencies=16,
        )
        model = TinyDecoderClassifier(
            embedding, d_model=32, n_classes=4, n_layers=1, n_heads=4
        )
        output = model(torch.tensor([[0, 1, 2], [0, 1, 2]]))
        self.assertEqual(tuple(output.shape), (2, 4))

if __name__ == "__main__":
    unittest.main()
