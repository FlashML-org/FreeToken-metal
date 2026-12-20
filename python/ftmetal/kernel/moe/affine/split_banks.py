"""Elastic split banks (FTMETAL_DECODE_SPLIT): an offload pool's slots from split_slot on lie in
extension banks of their own, so that the pool grows and shrinks by mapping only them.

A slot kernel's split variant takes each bank it reads by slot twice, the base bank and its
extension (<bank>_ext), and reads a slot's row at slot in the base bank or at slot - SPLIT_SLOT
in the extension. Only the row's address changes, so every output equals the one-bank kernel's
bit for bit.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import mlx.core as mx

# A bank read by slot: its name, then " + ", where the row's offset follows.
BANK_READ = r"(?<![\w.])({banks}) \+ "


def split_source(source: str, slot_line: str, banks: Sequence[str], reads: int) -> str:
    """source's split variant: after slot_line (which defines slot), is_ext and bank_row; each
    of reads reads of banks takes the extension past SPLIT_SLOT, at bank_row."""
    assert source.count(slot_line) == 1, slot_line
    source = source.replace(
        slot_line,
        slot_line
        + "\nconst bool is_ext = slot >= SPLIT_SLOT;"
        + "\nconst int bank_row = is_ext ? slot - SPLIT_SLOT : slot;",
    )
    pattern = re.compile(BANK_READ.format(banks="|".join(banks)))
    source, count = pattern.subn(r"(is_ext ? \1_ext : \1) + ", source)
    assert count == reads, (count, reads)
    rows = source.count("size_t(slot)")
    source = source.replace("size_t(slot)", "size_t(bank_row)")
    assert rows >= 1, "no row offset by slot"
    return source


def check_ext(ext: Sequence[mx.array], base: Sequence[mx.array], split_slot: int) -> None:
    """Each extension bank shaped as its base bank but for its slots, from split_slot >= 1."""
    assert split_slot >= 1, split_slot
    assert len(ext) == len(base), (len(ext), len(base))
    for ext_bank, bank in zip(ext, base):
        assert ext_bank.dtype == bank.dtype, (ext_bank.dtype, bank.dtype)
        assert ext_bank.shape[0] == ext[0].shape[0], (ext_bank.shape, ext[0].shape)
        assert ext_bank.shape[1:] == bank.shape[1:], (ext_bank.shape, bank.shape)


__all__ = ["check_ext", "split_source"]
