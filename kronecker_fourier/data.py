"""Synthetic word-family task for testing structural generalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import torch
from torch import Tensor


ROOTS: Tuple[str, ...] = (
    "network",
    "compute",
    "signal",
    "vector",
    "matrix",
    "tensor",
    "kernel",
    "model",
    "python",
    "memory",
    "binary",
    "token",
    # These pairs have exactly the same byte bags. Any method that merely adds
    # one vector per byte is mathematically unable to distinguish the pair.
    "angel",
    "glean",
    "listen",
    "silent",
)

PROMPTS: Tuple[str, ...] = ("classify", "identify", "family")
SPECIALS: Tuple[str, ...] = ("<bos>",)


@dataclass(frozen=True)
class Example:
    tokens: Tuple[str, ...]
    label: int
    kind: str
    word: str


def _substitute(word: str) -> str:
    index = len(word) // 2
    replacement = "z" if word[index] != "z" else "q"
    return word[:index] + replacement + word[index + 1 :]


def _transpose(word: str) -> str:
    index = max(0, len(word) // 2 - 1)
    chars = list(word)
    chars[index], chars[index + 1] = chars[index + 1], chars[index]
    return "".join(chars)


def _insert(word: str) -> str:
    index = len(word) // 2
    return word[:index] + "x" + word[index:]


def _delete(word: str) -> str:
    index = len(word) // 2
    return word[:index] + word[index + 1 :]


def training_variants(root: str) -> Tuple[str, ...]:
    return (root, root + "s", root + "ing")


def test_variants(root: str) -> Dict[str, str]:
    return {
        "substitution": _substitute(root),
        "transposition": _transpose(root),
        "insertion": _insert(root),
        "deletion": _delete(root),
    }


def build_examples() -> Tuple[List[Example], List[Example]]:
    train: List[Example] = []
    test: List[Example] = []
    for label, root in enumerate(ROOTS):
        for word in training_variants(root):
            for prompt in PROMPTS:
                train.append(Example(("<bos>", prompt, word), label, "train", word))
        for kind, word in test_variants(root).items():
            for prompt in PROMPTS:
                test.append(Example(("<bos>", prompt, word), label, kind, word))
    return train, test


def build_vocabulary(examples: Iterable[Example]) -> Tuple[List[str], Dict[str, int]]:
    surfaces = sorted({token for example in examples for token in example.tokens})
    token_to_id = {token: index for index, token in enumerate(surfaces)}
    return surfaces, token_to_id


def tensorize(
    examples: Sequence[Example], token_to_id: Dict[str, int]
) -> Tuple[Tensor, Tensor]:
    x = torch.tensor(
        [[token_to_id[token] for token in example.tokens] for example in examples],
        dtype=torch.long,
    )
    y = torch.tensor([example.label for example in examples], dtype=torch.long)
    return x, y
