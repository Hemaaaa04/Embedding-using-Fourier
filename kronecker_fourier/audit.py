"""Exact-collision and near-collision audits for fixed token code tables."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor


def _row_bytes(row: Tensor) -> bytes:
    """Return the exact CPU bit pattern of one contiguous tensor row."""

    return row.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


def exact_collision_groups(
    table: Tensor, surfaces: Sequence[str], dtype: torch.dtype
) -> List[List[str]]:
    """Find equal finite-precision rows belonging to different surfaces."""

    buckets: Dict[bytes, List[int]] = defaultdict(list)
    cast = table.detach().to(device="cpu", dtype=dtype)
    for index, row in enumerate(cast):
        buckets[_row_bytes(row)].append(index)
    groups = []
    for indices in buckets.values():
        distinct = list(dict.fromkeys(surfaces[index] for index in indices))
        if len(distinct) > 1:
            groups.append(distinct)
    return sorted(groups, key=lambda group: (-len(group), group))


def spectral_rank_statistics(table: Tensor) -> Dict[str, float | int]:
    """Return numerical and entropy-based rank for a 2-D code table."""

    float_table = table.detach().float().cpu()
    singular_values = torch.linalg.svdvals(float_table)
    squared = singular_values.square()
    probabilities = squared / squared.sum().clamp_min(torch.finfo(squared.dtype).eps)
    effective_rank = torch.exp(
        -(probabilities * probabilities.clamp_min(1e-30).log()).sum()
    )
    return {
        "matrix_rank_float32": int(torch.linalg.matrix_rank(float_table)),
        "effective_rank": float(effective_rank),
    }


def pair_cosines(table: Tensor, pairs: Iterable[Tuple[int, int]]) -> Tensor:
    """Cosines for selected row pairs without constructing a Gram matrix."""

    pair_list = list(pairs)
    if not pair_list:
        return torch.empty(0)
    code = F.normalize(table.detach().float().cpu(), dim=1)
    left = torch.tensor([pair[0] for pair in pair_list], dtype=torch.long)
    right = torch.tensor([pair[1] for pair in pair_list], dtype=torch.long)
    return (code[left] * code[right]).sum(dim=1).clamp(-1.0, 1.0)


def _histogram_quantile(counts: Tensor, edges: Tensor, quantile: float) -> float:
    if counts.sum() == 0:
        return math.nan
    target = math.floor(quantile * max(int(counts.sum()) - 1, 0)) + 1
    cumulative = counts.cumsum(dim=0)
    index = int(torch.searchsorted(cumulative, torch.tensor(target)).clamp_max(
        counts.numel() - 1
    ))
    return float((edges[index] + edges[index + 1]) / 2.0)


def streaming_cosine_histogram(
    table: Tensor,
    surfaces: Sequence[str] | None = None,
    *,
    bins: int = 200,
    block_size: int = 512,
    near_threshold: float = 0.95,
) -> Dict[str, object]:
    """Scan every distinct row pair with O(block_size^2) working memory."""

    if table.ndim != 2:
        raise ValueError("table must be 2-D")
    if surfaces is not None and len(surfaces) != table.size(0):
        raise ValueError("surfaces must align with table rows")
    if bins <= 1 or block_size <= 0:
        raise ValueError("bins must exceed one and block_size must be positive")
    code = F.normalize(table.detach().float().cpu(), dim=1)
    if surfaces is None:
        surface_ids = torch.arange(table.size(0))
    else:
        lookup = {surface: index for index, surface in enumerate(dict.fromkeys(surfaces))}
        surface_ids = torch.tensor([lookup[surface] for surface in surfaces])

    counts = torch.zeros(bins, dtype=torch.long)
    total_pairs = 0
    near_pairs = 0
    maximum = -1.0
    minimum = 1.0
    for left_start in range(0, code.size(0), block_size):
        left_stop = min(left_start + block_size, code.size(0))
        left = code[left_start:left_stop]
        left_ids = surface_ids[left_start:left_stop]
        for right_start in range(left_start, code.size(0), block_size):
            right_stop = min(right_start + block_size, code.size(0))
            right = code[right_start:right_stop]
            right_ids = surface_ids[right_start:right_stop]
            similarities = (left @ right.T).clamp(-1.0, 1.0)
            valid = left_ids.unsqueeze(1).ne(right_ids.unsqueeze(0))
            if right_start == left_start:
                valid &= torch.triu(
                    torch.ones_like(valid, dtype=torch.bool), diagonal=1
                )
            values = similarities[valid]
            if not values.numel():
                continue
            block_counts = torch.histc(values, bins=bins, min=-1.0, max=1.0)
            counts += block_counts.to(torch.long)
            total_pairs += values.numel()
            near_pairs += int(values.ge(near_threshold).sum())
            maximum = max(maximum, float(values.max()))
            minimum = min(minimum, float(values.min()))

    edges = torch.linspace(-1.0, 1.0, bins + 1)
    return {
        "bins": bins,
        "bin_edges": edges.tolist(),
        "counts": counts.tolist(),
        "total_distinct_surface_pairs": total_pairs,
        "near_threshold": near_threshold,
        "near_pair_count": near_pairs,
        "near_pair_fraction": near_pairs / max(total_pairs, 1),
        "minimum_cosine": minimum if total_pairs else math.nan,
        "maximum_cosine": maximum if total_pairs else math.nan,
        "minimum_gap_from_one": 1.0 - maximum if total_pairs else math.nan,
        "quantiles": {
            "p50": _histogram_quantile(counts, edges, 0.50),
            "p90": _histogram_quantile(counts, edges, 0.90),
            "p99": _histogram_quantile(counts, edges, 0.99),
            "p999": _histogram_quantile(counts, edges, 0.999),
        },
    }


def _duplicate_surface_groups(surfaces: Sequence[str]) -> List[List[int]]:
    indices: Dict[str, List[int]] = defaultdict(list)
    for index, surface in enumerate(surfaces):
        indices[surface].append(index)
    return [items for items in indices.values() if len(items) > 1]


def _top_cosine_pairs(
    table: Tensor,
    surfaces: Sequence[str],
    top_k: int,
    pairwise_limit: int,
) -> Dict[str, object]:
    # Exact collisions are always checked across the complete vocabulary. The
    # O(V^2) near-collision scan is complete up to pairwise_limit and otherwise
    # uses a deterministic evenly spaced subset whose coverage is reported.
    vocabulary_size = table.size(0)
    if vocabulary_size <= pairwise_limit:
        selected = torch.arange(vocabulary_size)
        complete = True
    else:
        selected = torch.linspace(
            0, vocabulary_size - 1, pairwise_limit, dtype=torch.float64
        ).round().to(torch.long).unique()
        complete = False

    code = F.normalize(table.detach().float().cpu().index_select(0, selected), dim=1)
    gram = code @ code.T
    row, column = torch.triu_indices(gram.size(0), gram.size(1), offset=1)
    # Repeated surface strings are not representation collisions.
    keep = torch.tensor(
        [surfaces[selected[i]] != surfaces[selected[j]] for i, j in zip(row, column)],
        dtype=torch.bool,
    )
    row, column = row[keep], column[keep]
    values = gram[row, column].clamp(-1.0, 1.0)
    count = min(top_k, values.numel())
    if count:
        best_values, order = torch.topk(values, count)
        pairs = [
            {
                "left": surfaces[int(selected[row[item]])],
                "right": surfaces[int(selected[column[item]])],
                "cosine": float(best_values[position]),
            }
            for position, item in enumerate(order)
        ]
        maximum = float(best_values[0])
    else:
        pairs = []
        maximum = math.nan
    return {
        "complete": complete,
        "tokens_scanned": int(selected.numel()),
        "maximum_distinct_surface_cosine": maximum,
        "top_pairs": pairs,
    }


def audit_code_table(
    table: Tensor,
    surfaces: Sequence[str],
    *,
    name: str,
    top_k: int = 10,
    pairwise_limit: int = 5000,
) -> Dict[str, object]:
    """Audit exact collisions at common dtypes and high-cosine near pairs."""

    if table.ndim != 2 or table.size(0) != len(surfaces):
        raise ValueError("table must have one 2-D row per surface")
    rank_statistics = spectral_rank_statistics(table)
    collisions = {
        "float32": exact_collision_groups(table, surfaces, torch.float32),
        "float16": exact_collision_groups(table, surfaces, torch.float16),
        "bfloat16": exact_collision_groups(table, surfaces, torch.bfloat16),
    }
    return {
        "name": name,
        "vocabulary_entries": len(surfaces),
        "distinct_surfaces": len(set(surfaces)),
        "duplicate_surface_index_groups": _duplicate_surface_groups(surfaces),
        "code_dim": int(table.size(1)),
        **rank_statistics,
        "exact_collision_group_count": {
            dtype: len(groups) for dtype, groups in collisions.items()
        },
        "exact_collision_groups": collisions,
        "near_collisions": _top_cosine_pairs(
            table, surfaces, top_k=top_k, pairwise_limit=pairwise_limit
        ),
    }
