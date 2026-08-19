"""Utilities for real-word edit-neighbor stress tests."""

from __future__ import annotations

import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set, Tuple

import torch
from torch import Tensor

from .audit import pair_cosines


IndexPair = Tuple[int, int]


def load_frequency_words(
    count: int,
    *,
    language: str = "en",
    word_list_path: str | None = None,
    min_length: int = 2,
    max_length: int = 32,
) -> Tuple[List[str], str]:
    """Load normalized real words from a file or wordfreq's frequency list."""

    if count <= 0:
        raise ValueError("count must be positive")
    if word_list_path:
        path = Path(word_list_path)
        candidates = path.read_text(encoding="utf-8").splitlines()
        source = str(path.resolve())
    else:
        try:
            from wordfreq import top_n_list
        except ImportError as error:
            raise RuntimeError(
                "wordfreq is required when --word-list is omitted; "
                "install requirements.txt or provide a UTF-8 word list"
            ) from error
        # Request extra entries because punctuation, digits, and one-letter
        # forms are removed below.
        candidates = top_n_list(language, max(count * 3, count + 100), ascii_only=False)
        source = f"wordfreq:{language}:top_n_list"

    words: List[str] = []
    seen = set()
    for candidate in candidates:
        word = candidate.strip().casefold()
        if (
            word in seen
            or not word.isalpha()
            or not min_length <= len(word) <= max_length
        ):
            continue
        seen.add(word)
        words.append(word)
        if len(words) == count:
            break
    if len(words) < count:
        raise ValueError(
            f"only {len(words)} usable words found; requested {count}"
        )
    return words, source


def build_real_edit_pairs(words: Sequence[str]) -> Dict[str, Set[IndexPair]]:
    """Find real-word one-edit, transposition, and anagram pairs."""

    index = {word: position for position, word in enumerate(words)}
    pairs: Dict[str, Set[IndexPair]] = {
        "substitution": set(),
        "insertion_deletion": set(),
        "transposition": set(),
        "anagram": set(),
    }

    substitution_patterns: Dict[Tuple[int, str], List[int]] = defaultdict(list)
    anagram_groups: Dict[Tuple[int, str], List[int]] = defaultdict(list)
    for word_index, word in enumerate(words):
        for position in range(len(word)):
            pattern = word[:position] + "\0" + word[position + 1 :]
            substitution_patterns[(position, pattern)].append(word_index)

            deleted = word[:position] + word[position + 1 :]
            if deleted in index and deleted != word:
                pairs["insertion_deletion"].add(
                    tuple(sorted((word_index, index[deleted])))
                )

        for position in range(len(word) - 1):
            if word[position] == word[position + 1]:
                continue
            transposed = (
                word[:position]
                + word[position + 1]
                + word[position]
                + word[position + 2 :]
            )
            if transposed in index:
                pairs["transposition"].add(
                    tuple(sorted((word_index, index[transposed])))
                )
        anagram_groups[(len(word), "".join(sorted(word)))].append(word_index)

    for group in substitution_patterns.values():
        if len(group) > 1:
            pairs["substitution"].update(tuple(sorted(pair)) for pair in combinations(group, 2))
    for group in anagram_groups.values():
        if len(group) > 1:
            pairs["anagram"].update(tuple(sorted(pair)) for pair in combinations(group, 2))
    return pairs


def histogram_for_pairs(
    table: Tensor, pairs: Iterable[IndexPair], bins: int
) -> Dict[str, object]:
    values = pair_cosines(table, pairs)
    counts = torch.histc(values, bins=bins, min=-1.0, max=1.0).to(torch.long)
    return {
        "count": int(values.numel()),
        "counts": counts.tolist(),
        "mean": float(values.mean()) if values.numel() else math.nan,
        "minimum": float(values.min()) if values.numel() else math.nan,
        "maximum": float(values.max()) if values.numel() else math.nan,
        "fraction_at_least_0_95": (
            float(values.ge(0.95).float().mean()) if values.numel() else math.nan
        ),
    }


def precision_recall_from_histograms(
    all_counts: Sequence[int], positive_counts: Sequence[int]
) -> Dict[str, object]:
    """Threshold curve for detecting real one-edit neighbors by cosine."""

    all_tensor = torch.tensor(all_counts, dtype=torch.long)
    positive = torch.tensor(positive_counts, dtype=torch.long)
    if all_tensor.shape != positive.shape:
        raise ValueError("histograms must have equal shapes")
    negative = (all_tensor - positive).clamp_min(0)
    true_positive = positive.flip(0).cumsum(0)
    false_positive = negative.flip(0).cumsum(0)
    total_positive = int(positive.sum())
    precision = true_positive.float() / (true_positive + false_positive).clamp_min(1)
    recall = true_positive.float() / max(total_positive, 1)
    recall_delta = torch.diff(torch.cat((torch.zeros(1), recall)))
    average_precision = float((precision * recall_delta).sum())
    bins = len(all_counts)
    points = []
    for reversed_index in range(bins):
        original_bin = bins - 1 - reversed_index
        points.append(
            {
                "threshold_lower_bound": -1.0 + 2.0 * original_bin / bins,
                "precision": float(precision[reversed_index]),
                "recall": float(recall[reversed_index]),
                "true_positive": int(true_positive[reversed_index]),
                "false_positive": int(false_positive[reversed_index]),
            }
        )
    return {
        "positive_pairs": total_positive,
        "average_precision_approximate": average_precision,
        "curve": points,
    }
