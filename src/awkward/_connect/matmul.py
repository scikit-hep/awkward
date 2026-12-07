# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""
Matrix multiplication (``@`` / ``np.matmul``) for Awkward Arrays.

The operands follow NumPy's rules: the last two dimensions of each operand
are the matrices, a one-dimensional operand is a vector, and all leading
dimensions are batch dimensions that broadcast against one another.

Unlike NumPy, any dimension may be variable-length, so each entry of a batch
can hold a matrix of a different shape, as long as the inner dimensions of the
two matrices that are multiplied together agree.
"""

from __future__ import annotations

import numpy

import awkward as ak
from awkward._layout import wrap_layout
from awkward._typing import Any, Mapping

__all__ = ["matmul"]


def _is_plain_numeric(form) -> bool:
    """
    True if *form* is nothing but (possibly variable-length) lists of numbers.

    Records, unions, missing values, strings, categoricals, and anything with
    a custom ``__list__`` or ``__record__`` name are not plain: they go through
    the usual ufunc machinery, so that behaviours can still overload
    ``np.matmul`` for them.
    """
    while True:
        parameters = form.parameters
        if (
            parameters.get("__array__") is not None
            or parameters.get("__list__") is not None
            or parameters.get("__record__") is not None
        ):
            return False
        if form.is_unknown:
            return True
        elif form.is_numpy:
            return numpy.dtype(form.primitive).kind in "biufc"
        elif form.is_option or form.is_record or form.is_union:
            return False
        elif form.is_list or form.is_regular or form.is_indexed:
            form = form.content
        else:
            return False


def _is_regular(form) -> bool:
    while True:
        if form.is_numpy:
            return True
        elif form.is_regular:
            form = form.content
        else:
            return False


def handles(inputs) -> bool:
    """
    True if :func:`matmul` should handle these ``np.matmul`` inputs, which have
    already been passed through ``_array_ufunc_custom_cast``.
    """
    if len(inputs) != 2:
        return False
    has_content = False
    for x in inputs:
        if isinstance(x, ak.contents.Content):
            has_content = True
            if not _is_plain_numeric(x.form):
                return False
        elif isinstance(x, ak.record.Record):
            return False
    return has_content


def _ndim(layout: ak.contents.Content) -> int:
    lo, hi = layout.minmax_depth
    if lo != hi:
        raise ValueError(
            "matrix multiplication (`@` or `np.matmul`) needs operands with a "
            f"uniform number of dimensions, not {lo} to {hi}"
        )
    return lo


def matmul(
    inputs,
    kwargs: dict[str, Any],
    backend,
    behavior: Mapping | None,
    attrs: Mapping | None,
):
    """
    Compute ``np.matmul(*inputs)`` for plain numeric Awkward layouts (see
    :func:`handles`).
    """
    if kwargs:
        raise TypeError(
            "matrix multiplication (`@` or `np.matmul`) on Awkward Arrays does not "
            "support the {} argument(s)".format(", ".join(map(repr, sorted(kwargs))))
        )

    layouts = []
    for x in inputs:
        if not isinstance(x, ak.contents.Content):
            x = ak.operations.to_layout(
                x, allow_record=False, primitive_policy="pass-through"
            )
            if not isinstance(x, ak.contents.Content):
                raise ValueError(
                    "matmul: Input operand does not have enough dimensions "
                    "(a scalar cannot be matrix-multiplied)"
                )
            x = x.to_backend(backend)
        layouts.append(x)
    left, right = layouts
    left_ndim, right_ndim = _ndim(left), _ndim(right)

    # Fully regular data on an eager backend: let the backend do it, which
    # matches NumPy exactly (dtypes, zero-length inner dimensions, ...).
    if (
        backend.name in ("cpu", "cuda")
        and _is_regular(left.form)
        and _is_regular(right.form)
    ):
        left_data = left.to_backend_array(allow_missing=False)
        right_data = right.to_backend_array(allow_missing=False)
        result = backend.nplike._module.matmul(left_data, right_data)
        if left_ndim == 1 and right_ndim == 1:
            return result[()]
        return wrap_layout(
            ak.contents.NumpyArray(result, backend=backend),
            behavior=behavior,
            attrs=attrs,
        )

    # General (variable-length) case, written in terms of broadcasting:
    #
    #     out[..., i, k] = sum_j left[..., i, j] * right[..., j, k]
    a = ak.highlevel.Array(left)
    b = ak.highlevel.Array(right)

    if left_ndim == 1 and right_ndim == 1:
        try:
            product = a * b
        except ValueError as err:
            raise ValueError(
                "matmul: vectors of different lengths cannot be multiplied"
            ) from err
        return ak.operations.sum(product, axis=-1)

    # A vector on the left is a row; on the right, it is a column.
    if left_ndim == 1:
        a = a[numpy.newaxis, :]
    if right_ndim == 1:
        b = b[:, numpy.newaxis]

    # Batch dimensions are aligned on the right, as in NumPy.
    a_ndim, b_ndim = max(left_ndim, 2), max(right_ndim, 2)
    if a_ndim < b_ndim:
        a = a[(numpy.newaxis,) * (b_ndim - a_ndim)]
    elif b_ndim < a_ndim:
        b = b[(numpy.newaxis,) * (a_ndim - b_ndim)]

    try:
        product = a[..., :, :, numpy.newaxis] * b[..., numpy.newaxis, :, :]
    except ValueError as err:
        raise ValueError(
            "matmul: the matrices' inner dimensions (columns on the left, rows "
            "on the right) must match in every entry, and batch dimensions must "
            "broadcast"
        ) from err
    out = ak.operations.sum(product, axis=-2)

    if _is_bool(left.form) and _is_bool(right.form):
        out = out != 0

    # Remove the dimensions that were added for vector operands.
    if left_ndim == 1:
        out = out[..., 0, :]
    if right_ndim == 1:
        out = out[..., 0]

    return wrap_layout(ak.operations.to_layout(out), behavior=behavior, attrs=attrs)


def _is_bool(form) -> bool:
    while not (form.is_numpy or form.is_unknown):
        form = form.content
    return form.is_numpy and form.primitive == "bool"
