# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE
"""Eager RegularArray cuda.compute implementations, copied verbatim from
src/awkward/_connect/cuda/_compute.py at e26bb410c676c17eb24e028d8d88196c72800d74.

Not imported directly: tests/test_4485_regular_prepared.py reads this file and
``compare.restore`` executes these three functions into a namespace that
provides ``cp``, so the test does not need ``git show`` of the base commit
(CI checkouts are shallow).
"""

# ruff: noqa: F821  # Names are supplied by the AST-execution namespace.
# pylint: skip-file


def awkward_RegularArray_getitem_next_range(
    tocarry, regular_start, step, length, size, nextsize
):
    if length == 0 or nextsize == 0:
        return

    # Vectorised CuPy (minimal allocation): a fresh `fill` closure each call
    # leaked `tocarry` via unary_transform's op-identity-keyed cache. Computes the
    # carry in place; the common nextsize==1 case needs a single buffer.
    dtype = tocarry.dtype.type
    n = length * nextsize
    out = cp.arange(n, dtype=dtype)
    if nextsize == 1:
        out *= dtype(size)
        out += dtype(regular_start)
    else:
        j = out % nextsize
        out //= nextsize
        out *= dtype(size)
        out += dtype(regular_start)
        j *= dtype(step)
        out += j
    tocarry[:n] = out


def awkward_RegularArray_getitem_next_array(
    tocarry, toadvanced, fromarray, length, lenarray, size
):
    if length == 0 or lenarray == 0:
        return

    # Vectorised CuPy (minimal allocation): the per-call `fill_both` closure
    # leaked via unary_transform's op-identity-keyed cache. Reuses one arange
    # buffer in place (i = k // lenarray) to stay within the per-call budget.
    dtype = tocarry.dtype.type
    n = length * lenarray
    k = cp.arange(n, dtype=dtype)
    j = k % lenarray
    toadvanced[:n] = j
    k //= lenarray
    k *= dtype(size)
    k += fromarray[j].astype(dtype, copy=False)
    tocarry[:n] = k


def awkward_RegularArray_getitem_carry(tocarry, fromcarry, lencarry, size):
    if lencarry == 0 or size == 0:
        return

    # Vectorised CuPy: the `fill` closure captured the device array `fromcarry`,
    # defeating cuda.compute's cache and leaking `tocarry` per call.
    dtype = tocarry.dtype.type
    k = cp.arange(lencarry * size, dtype=dtype)
    i = k // size
    j = k % size
    tocarry[: lencarry * size] = (
        fromcarry[i].astype(dtype, copy=False) * dtype(size) + j
    )
