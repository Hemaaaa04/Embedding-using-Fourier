"""Three interchangeable token embedding layers.

The structured layers receive ordinary token IDs, just like ``nn.Embedding``.
They differ only in how the token ID is converted into a fixed code before a
shared learned projection.
"""

from __future__ import annotations

import hashlib
import math
from functools import lru_cache
from typing import Dict, Iterable, Literal, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def utf8_safe_truncate(raw: bytes, max_bytes: int) -> bytes:
    """Return at most ``max_bytes`` without ending inside a UTF-8 codepoint."""

    if max_bytes < 0:
        raise ValueError("max_bytes must be non-negative")
    if len(raw) <= max_bytes:
        return raw
    for end in range(max_bytes, max(max_bytes - 4, -1), -1):
        try:
            raw[:end].decode("utf-8")
            return raw[:end]
        except UnicodeDecodeError:
            continue
    return b""


def _z_normalize_rows(table: Tensor, eps: float = 1e-6) -> Tensor:
    mean = table.mean(dim=-1, keepdim=True)
    # Match torch.std's default used by the reference Kronecker implementation.
    std = table.std(dim=-1, keepdim=True)
    return (table - mean) / (std + eps)


def _validate_surfaces(surfaces: Sequence[str]) -> None:
    if not surfaces:
        raise ValueError("surfaces cannot be empty")
    if not all(isinstance(item, str) for item in surfaces):
        raise TypeError("every token surface must be a string")


class DenseTokenEmbedding(nn.Module):
    """The ordinary learned row-per-token baseline."""

    def __init__(self, surfaces: Sequence[str], d_model: int) -> None:
        super().__init__()
        _validate_surfaces(surfaces)
        self.surfaces = tuple(surfaces)
        self.embedding = nn.Embedding(len(surfaces), d_model)

    @property
    def code_dim(self) -> int:
        return len(self.surfaces)

    @property
    def input_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, token_ids: Tensor) -> Tensor:
        return self.embedding(token_ids)


class KroneckerTokenEmbedding(nn.Module):
    """Fixed byte-position one-hot grid followed by one learned projection.

    For a token with bytes ``b[p]`` this builds

        kappa = sum_p one_hot(b[p]) tensor_product one_hot(p) / sqrt(L)

    then applies per-token z-normalization and a shared linear projection.
    """

    def __init__(
        self,
        surfaces: Sequence[str],
        d_model: int,
        pos_dim: int = 16,
        char_dim: int = 256,
        z_normalize: bool = True,
    ) -> None:
        super().__init__()
        _validate_surfaces(surfaces)
        if char_dim != 256:
            raise ValueError("this UTF-8 byte implementation requires char_dim=256")
        if pos_dim <= 0:
            raise ValueError("pos_dim must be positive")

        self.surfaces = tuple(surfaces)
        self.pos_dim = pos_dim
        self.char_dim = char_dim
        self._code_dim = char_dim * pos_dim

        table = self.encode_surfaces(surfaces, z_normalize=z_normalize)
        self.register_buffer("code_table", table, persistent=True)
        self.projection = nn.Linear(self._code_dim, d_model, bias=False)
        nn.init.normal_(self.projection.weight, std=1.0 / math.sqrt(self._code_dim))

    @property
    def code_dim(self) -> int:
        return self._code_dim

    @property
    def input_parameter_count(self) -> int:
        return self.projection.weight.numel()

    def encode_surfaces(
        self, surfaces: Iterable[str], z_normalize: bool = True
    ) -> Tensor:
        rows = []
        for surface in surfaces:
            raw = utf8_safe_truncate(surface.encode("utf-8"), self.pos_dim)
            row = torch.zeros(self._code_dim, dtype=torch.float32)
            length = len(raw)
            if length:
                scale = 1.0 / math.sqrt(length)
                for position, byte_value in enumerate(raw):
                    row[byte_value * self.pos_dim + position] = scale
            rows.append(row)
        table = torch.stack(rows)
        return _z_normalize_rows(table) if z_normalize else table

    def forward(self, token_ids: Tensor) -> Tensor:
        fixed_code = self.code_table[token_ids]
        return self.projection(fixed_code)


Spectrum = Literal["full", "low", "mixed"]


def _make_frequencies(
    n_frequencies: int, pos_dim: int, spectrum: Spectrum
) -> Tensor:
    """Create radians-per-byte-position frequencies for a chosen spectrum."""

    if n_frequencies <= 0:
        raise ValueError("n_frequencies must be positive")
    if spectrum == "full":
        # Repeated complete DFT grids. A complete grid produces a delta-like
        # position kernel for integer offsets smaller than pos_dim.
        indices = torch.arange(n_frequencies, dtype=torch.float32) % pos_dim
        return 2.0 * math.pi * indices / pos_dim
    if spectrum == "low":
        # Slowly rotating waves: neighboring byte positions remain similar.
        return torch.linspace(
            2.0 * math.pi / (16.0 * pos_dim),
            2.0 * math.pi / 8.0,
            n_frequencies,
        )
    if spectrum == "mixed":
        # Half smooth/local, half order-sensitive/full-band.
        n_low = n_frequencies // 2
        n_full = n_frequencies - n_low
        low = torch.linspace(
            2.0 * math.pi / (16.0 * pos_dim),
            2.0 * math.pi / 8.0,
            max(n_low, 1),
        )[:n_low]
        full_indices = torch.arange(n_full, dtype=torch.float32) % pos_dim
        full = 2.0 * math.pi * full_indices / pos_dim
        return torch.cat((low, full))
    raise ValueError(f"unknown spectrum: {spectrum!r}")


class RealFourierBindingEmbedding(nn.Module):
    """Compressed real Fourier binding of byte identity and byte position.

    Each byte has a deterministic random phase in every frequency channel.
    Position rotates the phase. Bound byte-position vectors are added, then a
    shared learned projection maps the fixed code into ``d_model``.

    Complex notation is unnecessary: every phasor is stored as its real
    ``(cos, sin)`` pair.
    """

    def __init__(
        self,
        surfaces: Sequence[str],
        d_model: int,
        pos_dim: int = 16,
        n_frequencies: int = 64,
        spectrum: Spectrum = "mixed",
        phase_seed: int = 1729,
        include_eos: bool = True,
        z_normalize: bool = True,
    ) -> None:
        super().__init__()
        _validate_surfaces(surfaces)
        if pos_dim <= 0:
            raise ValueError("pos_dim must be positive")

        self.surfaces = tuple(surfaces)
        self.pos_dim = pos_dim
        self.n_frequencies = n_frequencies
        self.spectrum = spectrum
        self.include_eos = include_eos
        self.z_normalize = z_normalize
        self._code_dim = 2 * n_frequencies

        generator = torch.Generator(device="cpu").manual_seed(phase_seed)
        # Symbols 0..255 are bytes; symbol 256 is an explicit end marker.
        phases = 2.0 * math.pi * torch.rand(
            (257, n_frequencies), generator=generator
        )
        frequencies = _make_frequencies(n_frequencies, pos_dim, spectrum)
        self.register_buffer("byte_phases", phases, persistent=True)
        self.register_buffer("frequencies", frequencies, persistent=True)

        table = self.encode_surfaces(surfaces)
        self.register_buffer("code_table", table, persistent=True)
        self.projection = nn.Linear(self._code_dim, d_model, bias=False)
        nn.init.normal_(self.projection.weight, std=1.0 / math.sqrt(self._code_dim))

    @property
    def code_dim(self) -> int:
        return self._code_dim

    @property
    def input_parameter_count(self) -> int:
        return self.projection.weight.numel()

    def encode_surfaces(self, surfaces: Iterable[str]) -> Tensor:
        rows = []
        for surface in surfaces:
            raw = utf8_safe_truncate(surface.encode("utf-8"), self.pos_dim)
            symbols = list(raw)
            positions = list(range(len(raw)))
            if self.include_eos:
                symbols.append(256)
                positions.append(len(raw))

            if not symbols:
                row = torch.zeros(self._code_dim, dtype=torch.float32)
            else:
                symbol_ids = torch.tensor(symbols, dtype=torch.long)
                pos = torch.tensor(positions, dtype=torch.float32).unsqueeze(1)
                angles = self.byte_phases[symbol_ids] + pos * self.frequencies
                scale = 1.0 / math.sqrt(len(symbols) * self.n_frequencies)
                real = torch.cos(angles).sum(dim=0) * scale
                imag = torch.sin(angles).sum(dim=0) * scale
                row = torch.cat((real, imag))
            rows.append(row)
        table = torch.stack(rows)
        return _z_normalize_rows(table) if self.z_normalize else table

    def position_kernel(self, offsets: Tensor | Sequence[int]) -> Tensor:
        """Return mean_k cos(omega_k * offset), the designed locality kernel."""

        delta = torch.as_tensor(offsets, dtype=self.frequencies.dtype)
        return torch.cos(delta.unsqueeze(-1) * self.frequencies).mean(dim=-1)

    def forward(self, token_ids: Tensor) -> Tensor:
        fixed_code = self.code_table[token_ids]
        return self.projection(fixed_code)


@lru_cache(maxsize=None)
def _low_coherence_partial_fourier_phases(n_frequencies: int) -> Tensor:
    """Build a deterministic unit-modulus byte codebook with low coherence.

    The 257 symbols (256 bytes plus EOS) are rows of a partial 257-point DFT.
    We select a multiplicative sequence of DFT columns and deterministically
    choose the generator with the lowest maximum real-code coherence.
    """

    n_symbols = 257  # Prime: convenient for a complete finite Fourier frame.
    if not 1 <= n_frequencies <= 256:
        raise ValueError("partial-Fourier codebook requires 1 <= K <= 256")

    symbols = torch.arange(n_symbols, dtype=torch.float64).unsqueeze(1)
    best_phases = None
    best_coherence = float("inf")
    # Searching a small deterministic generator set is fast and produces much
    # lower worst-case coherence than taking consecutive Fourier columns.
    for generator in range(2, 65):
        columns = []
        value = 1
        for _ in range(n_frequencies):
            columns.append(value)
            value = (value * generator) % n_symbols
        if len(set(columns)) != n_frequencies:
            continue
        column_tensor = torch.tensor(columns, dtype=torch.float64).unsqueeze(0)
        phases = 2.0 * math.pi * symbols * column_tensor / n_symbols
        code = torch.cat((torch.cos(phases), torch.sin(phases)), dim=1)
        code = code / math.sqrt(n_frequencies)
        gram = code @ code.T
        gram.fill_diagonal_(0.0)
        coherence = float(gram.abs().max())
        if coherence < best_coherence:
            best_coherence = coherence
            best_phases = phases

    if best_phases is None:
        raise RuntimeError("could not construct a partial-Fourier phase codebook")
    return best_phases.to(torch.float32)


def _make_aperiodic_mixed_frequencies(
    n_frequencies: int, reference_pos_dim: int
) -> Tensor:
    """Mixed smooth/full-band frequencies without a short period-P repeat."""

    if n_frequencies <= 0 or reference_pos_dim <= 0:
        raise ValueError("n_frequencies and reference_pos_dim must be positive")
    n_low = n_frequencies // 2
    n_high = n_frequencies - n_low

    if n_low:
        low_start = 2.0 * math.pi / (64.0 * reference_pos_dim)
        low_end = math.pi / 6.0
        low = torch.exp(
            torch.linspace(math.log(low_start), math.log(low_end), n_low)
        )
    else:
        low = torch.empty(0)

    # Irrational-rotation sampling spreads the high bank across (0, pi) and
    # avoids the exact position p == p + P alias of a P-point DFT grid.
    golden_ratio = (1.0 + math.sqrt(5.0)) / 2.0
    index = torch.arange(1, n_high + 1, dtype=torch.float32)
    fractional = torch.frac(index * golden_ratio)
    high = math.pi * (0.10 + 0.90 * fractional)
    return torch.cat((low.to(torch.float32), high)).clamp(1e-5, math.pi - 1e-5)


def _fingerprint_digest(raw: bytes, bits: int, seed: int) -> bytes:
    if bits <= 0 or bits > 512:
        raise ValueError("fingerprint_bits must be in [1, 512]")
    digest_bytes = (bits + 7) // 8
    key = seed.to_bytes(16, byteorder="little", signed=False)
    digest = bytearray(hashlib.blake2b(raw, digest_size=digest_bytes, key=key).digest())
    # Ignore padding bits when B is not divisible by eight. Seed selection and
    # the real-valued fingerprint lane must judge exactly the same B bits.
    if bits % 8:
        digest[-1] &= (1 << (bits % 8)) - 1
    return bytes(digest)


def _select_collision_free_fingerprint_seed(
    raw_surfaces: Sequence[bytes], bits: int, initial_seed: int
) -> Tuple[int, int]:
    """Return a collision-free seed and the number of candidates examined."""

    unique_raw = tuple(dict.fromkeys(raw_surfaces))
    for offset in range(4096):
        seed = initial_seed + offset
        digests = [_fingerprint_digest(raw, bits, seed) for raw in unique_raw]
        if len(digests) == len(set(digests)):
            return seed, offset + 1
    raise RuntimeError(
        "could not find a collision-free full-string fingerprint seed; "
        "increase fingerprint_bits"
    )


def _fingerprints_to_tensor(
    raw_surfaces: Sequence[bytes], bits: int, seed: int
) -> Tensor:
    rows = []
    for raw in raw_surfaces:
        digest = _fingerprint_digest(raw, bits, seed)
        values = []
        for bit_index in range(bits):
            byte = digest[bit_index // 8]
            bit = (byte >> (bit_index % 8)) & 1
            values.append(1.0 if bit else -1.0)
        rows.append(values)
    return torch.tensor(rows, dtype=torch.float32) / math.sqrt(bits)


def _length_feature_table(lengths: Tensor, reference_pos_dim: int) -> Tensor:
    """Five explicit, normalized length features for arbitrary byte lengths."""

    values = lengths.to(torch.float32)
    log_length = torch.log1p(values) / math.log1p(reference_pos_dim)
    features = torch.stack(
        (
            log_length,
            torch.sin(2.0 * math.pi * values / 8.0),
            torch.cos(2.0 * math.pi * values / 8.0),
            torch.sin(2.0 * math.pi * values / 257.0),
            torch.cos(2.0 * math.pi * values / 257.0),
        ),
        dim=-1,
    )
    return F.normalize(features, dim=-1)


class CollisionSafeFourierEmbedding(nn.Module):
    """MS-RFBE v2: untruncated, low-coherence, identity-preserving Fourier.

    The local lane binds every UTF-8 byte to its absolute position using an
    aperiodic mixed spectrum. A full-string fingerprint lane prevents silent
    prefix collisions on the audited vocabulary, while an explicit length lane
    removes reliance on amplitude for length. Only the shared projection is
    required to be learned; spectrum deltas and a residual MLP are optional.
    """

    def __init__(
        self,
        surfaces: Sequence[str],
        d_model: int,
        reference_pos_dim: int = 16,
        n_frequencies: int = 64,
        fingerprint_bits: int = 64,
        fingerprint_scale: float = 0.15,
        length_scale: float = 0.10,
        fingerprint_seed: int = 2027,
        learnable_spectrum: bool = False,
        max_frequency_shift: float | None = None,
        residual_mlp_hidden: int = 0,
    ) -> None:
        super().__init__()
        _validate_surfaces(surfaces)
        if reference_pos_dim <= 0:
            raise ValueError("reference_pos_dim must be positive")
        if not 1 <= fingerprint_bits <= 512:
            raise ValueError("fingerprint_bits must be in [1, 512]")
        if fingerprint_scale <= 0.0:
            raise ValueError("fingerprint_scale must be positive")
        if length_scale < 0.0:
            raise ValueError("length_scale must be non-negative")
        if residual_mlp_hidden < 0:
            raise ValueError("residual_mlp_hidden must be non-negative")

        self.surfaces = tuple(surfaces)
        self.reference_pos_dim = reference_pos_dim
        self.n_frequencies = n_frequencies
        self.fingerprint_bits = fingerprint_bits
        self.fingerprint_scale = fingerprint_scale
        self.length_scale = length_scale
        self.learnable_spectrum = learnable_spectrum
        self.length_feature_dim = 5
        self._code_dim = 2 * n_frequencies + fingerprint_bits + self.length_feature_dim

        raw_surfaces = tuple(surface.encode("utf-8") for surface in surfaces)
        max_length = max(1, max(len(raw) for raw in raw_surfaces))
        byte_buffer = torch.zeros((len(surfaces), max_length), dtype=torch.long)
        lengths = torch.tensor([len(raw) for raw in raw_surfaces], dtype=torch.long)
        for row, raw in enumerate(raw_surfaces):
            if raw:
                byte_buffer[row, : len(raw)] = torch.tensor(list(raw), dtype=torch.long)
        self.max_byte_length = max(len(raw) for raw in raw_surfaces)
        self.register_buffer("byte_buffer", byte_buffer, persistent=True)
        self.register_buffer("length_buffer", lengths, persistent=True)

        phases = _low_coherence_partial_fourier_phases(n_frequencies).clone()
        base_frequencies = _make_aperiodic_mixed_frequencies(
            n_frequencies, reference_pos_dim
        )
        self.register_buffer("byte_phases", phases, persistent=True)
        self.register_buffer("base_frequencies", base_frequencies, persistent=True)

        if max_frequency_shift is None:
            max_frequency_shift = math.pi / (8.0 * reference_pos_dim)
        self.max_frequency_shift = float(max_frequency_shift)
        if learnable_spectrum:
            self.frequency_delta = nn.Parameter(torch.zeros(n_frequencies))
        else:
            self.register_parameter("frequency_delta", None)

        chosen_seed, seed_attempts = _select_collision_free_fingerprint_seed(
            raw_surfaces, fingerprint_bits, fingerprint_seed
        )
        self.fingerprint_seed = chosen_seed
        self.fingerprint_seed_attempts = seed_attempts
        self.fingerprint_seed_offset = seed_attempts - 1
        fingerprints = _fingerprints_to_tensor(
            raw_surfaces, fingerprint_bits, chosen_seed
        )
        self.register_buffer("fingerprint_table", fingerprints, persistent=True)
        self.register_buffer(
            "length_feature_table",
            _length_feature_table(lengths, reference_pos_dim),
            persistent=True,
        )

        all_ids = torch.arange(len(surfaces), dtype=torch.long)
        with torch.no_grad():
            initial_local_table = self._compute_local_codes_for_ids(all_ids)

        # Fixed-spectrum codes can be cached. Learned-spectrum codes must be
        # reconstructed so gradients reach frequency_delta.
        self.register_buffer("_cached_code_table", torch.empty(0), persistent=False)
        self.register_buffer("_cached_local_table", torch.empty(0), persistent=False)
        if not learnable_spectrum:
            with torch.no_grad():
                self._cached_local_table = initial_local_table
                self._cached_code_table = self._compute_codes_for_ids(all_ids)

        self.projection = nn.Linear(self._code_dim, d_model, bias=False)
        nn.init.normal_(self.projection.weight, std=1.0 / math.sqrt(self._code_dim))

        self.residual_mlp_hidden = residual_mlp_hidden
        if residual_mlp_hidden > 0:
            self.residual_mlp = nn.Sequential(
                nn.Linear(self._code_dim, residual_mlp_hidden, bias=False),
                nn.GELU(),
                nn.Linear(residual_mlp_hidden, d_model, bias=False),
            )
            # sigmoid(-4) ~= 0.018: nonlinear path starts as a small residual.
            self.residual_gate_logit = nn.Parameter(torch.tensor(-4.0))
        else:
            self.residual_mlp = None
            self.register_parameter("residual_gate_logit", None)

    @property
    def code_dim(self) -> int:
        return self._code_dim

    @property
    def frequencies(self) -> Tensor:
        if self.frequency_delta is None:
            return self.base_frequencies
        shifted = self.base_frequencies + self.max_frequency_shift * torch.tanh(
            self.frequency_delta
        )
        return shifted.clamp(1e-5, math.pi - 1e-5)

    @property
    def code_table(self) -> Tensor:
        if self._cached_code_table.numel():
            return self._cached_code_table
        return self.code_table_snapshot()

    @property
    def input_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _compute_local_codes_for_ids(self, token_ids: Tensor) -> Tensor:
        original_shape = token_ids.shape
        flat_ids = token_ids.reshape(-1)
        bytes_for_tokens = self.byte_buffer.index_select(0, flat_ids)
        lengths = self.length_buffer.index_select(0, flat_ids)
        max_length = bytes_for_tokens.size(1)

        positions = torch.arange(
            max_length, device=bytes_for_tokens.device, dtype=torch.float32
        )
        valid = positions.unsqueeze(0) < lengths.unsqueeze(1)
        phases = self.byte_phases[bytes_for_tokens]
        angles = phases + positions.view(1, -1, 1) * self.frequencies.view(1, 1, -1)
        mask = valid.unsqueeze(-1).to(angles.dtype)
        real = (torch.cos(angles) * mask).sum(dim=1)
        imag = (torch.sin(angles) * mask).sum(dim=1)

        # The EOS symbol is 256 and is rotated to the first position after the
        # final byte. It is always present, including for an empty string.
        eos_angles = self.byte_phases[256].unsqueeze(0) + (
            lengths.to(torch.float32).unsqueeze(1) * self.frequencies.unsqueeze(0)
        )
        real = real + torch.cos(eos_angles)
        imag = imag + torch.sin(eos_angles)
        count = lengths.to(torch.float32).add(1.0).unsqueeze(1)
        local = torch.cat((real, imag), dim=-1) / torch.sqrt(
            count * self.n_frequencies
        )
        local = F.normalize(local, dim=-1)
        return local.view(*original_shape, 2 * self.n_frequencies)

    def _compute_codes_for_ids(self, token_ids: Tensor) -> Tensor:
        original_shape = token_ids.shape
        flat_ids = token_ids.reshape(-1)
        local = self._compute_local_codes_for_ids(flat_ids)

        fingerprint = self.fingerprint_table.index_select(0, flat_ids)
        length_features = self.length_feature_table.index_select(0, flat_ids)
        combined = torch.cat(
            (
                local,
                self.fingerprint_scale * fingerprint,
                self.length_scale * length_features,
            ),
            dim=-1,
        )
        # RMS-like final scaling keeps projection initialization well behaved
        # without erasing the relative lane scales.
        combined = F.normalize(combined, dim=-1) * math.sqrt(self._code_dim)
        return combined.view(*original_shape, self._code_dim)

    def local_code_table_snapshot(self, chunk_size: int = 2048) -> Tensor:
        """Materialize the Fourier locality lane without identity features."""

        if self._cached_local_table.numel():
            return self._cached_local_table
        chunks = []
        for start in range(0, len(self.surfaces), chunk_size):
            stop = min(start + chunk_size, len(self.surfaces))
            ids = torch.arange(start, stop, device=self.byte_buffer.device)
            chunks.append(self._compute_local_codes_for_ids(ids))
        return torch.cat(chunks, dim=0)

    def code_table_snapshot(self, chunk_size: int = 2048) -> Tensor:
        """Materialize current codes for auditing, including learned spectra."""

        chunks = []
        for start in range(0, len(self.surfaces), chunk_size):
            stop = min(start + chunk_size, len(self.surfaces))
            ids = torch.arange(start, stop, device=self.byte_buffer.device)
            chunks.append(self._compute_codes_for_ids(ids))
        return torch.cat(chunks, dim=0)

    def position_kernel(self, offsets: Tensor | Sequence[int]) -> Tensor:
        delta = torch.as_tensor(
            offsets, dtype=self.frequencies.dtype, device=self.frequencies.device
        )
        return torch.cos(delta.unsqueeze(-1) * self.frequencies).mean(dim=-1)

    def byte_codebook_coherence(self) -> Tensor:
        code = torch.cat(
            (torch.cos(self.byte_phases), torch.sin(self.byte_phases)), dim=-1
        ) / math.sqrt(self.n_frequencies)
        gram = code @ code.T
        mask = ~torch.eye(gram.size(0), dtype=torch.bool, device=gram.device)
        return gram[mask].abs().max()

    def regularization_terms(
        self, target_locality: float = 0.5, locality_sigma: float = 1.5
    ) -> Dict[str, Tensor]:
        """Kernel target, frequency diversity, and bounded-delta penalties."""

        device = self.frequencies.device
        offsets = torch.arange(
            0, self.reference_pos_dim, device=device, dtype=torch.float32
        )
        kernel = self.position_kernel(offsets)
        smooth = torch.exp(-(offsets**2) / (2.0 * locality_sigma**2))
        target = target_locality * smooth
        target[0] = 1.0
        kernel_loss = F.mse_loss(kernel, target)

        pairwise = torch.abs(
            self.frequencies.unsqueeze(0) - self.frequencies.unsqueeze(1)
        )
        mask = ~torch.eye(
            self.n_frequencies, dtype=torch.bool, device=device
        )
        diversity_scale = math.pi / max(self.n_frequencies, 1)
        diversity_loss = torch.exp(
            -((pairwise[mask] / max(diversity_scale, 1e-6)) ** 2)
        ).mean()
        if self.frequency_delta is None:
            delta_loss = torch.zeros((), device=device)
        else:
            delta_loss = self.frequency_delta.square().mean()
        return {
            "kernel": kernel_loss,
            "diversity": diversity_loss,
            "delta": delta_loss,
        }

    def regularization_loss(self) -> Tensor:
        terms = self.regularization_terms()
        return (
            terms["kernel"]
            + 0.05 * terms["diversity"]
            + 0.01 * terms["delta"]
        )

    def forward(self, token_ids: Tensor) -> Tensor:
        if self._cached_code_table.numel():
            code = self._cached_code_table[token_ids]
        else:
            code = self._compute_codes_for_ids(token_ids)
        output = self.projection(code)
        if self.residual_mlp is not None:
            if self._cached_code_table.numel():
                code = self._cached_code_table[token_ids]
            else:
                code = self._compute_codes_for_ids(token_ids)
            gate = torch.sigmoid(self.residual_gate_logit)
            output = output + gate * self.residual_mlp(code)
        return output


def additive_byte_bag(surface: str, phase_seed: int = 99, dim: int = 32) -> Tensor:
    """A deliberately orderless negative control: sum one vector per byte."""

    generator = torch.Generator(device="cpu").manual_seed(phase_seed)
    byte_vectors = torch.randn((256, dim), generator=generator)
    raw = surface.encode("utf-8")
    if not raw:
        return torch.zeros(dim)
    return byte_vectors[torch.tensor(list(raw), dtype=torch.long)].sum(dim=0)
