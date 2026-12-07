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

import itertools

import numpy

import awkward as ak
from awkward._layout import wrap_layout
from awkward._namedaxis import NAMED_AXIS_KEY
from awkward._nplikes.shape import unknown_length
from awkward._nplikes.typetracer import TypeTracerArray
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
        elif form.is_regular or (form.is_indexed and not form.is_option):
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

    # The output's dimensions are not the inputs' dimensions (one is contracted
    # away and vectors lose one), so named axes cannot be carried over.
    if attrs is not None and NAMED_AXIS_KEY in attrs:
        attrs = {k: v for k, v in attrs.items() if k != NAMED_AXIS_KEY}

    if (
        backend.name == "typetracer"
        and _is_regular(left.form)
        and _is_regular(right.form)
    ):
        result = _typetracer_regular(
            left.to_backend_array(allow_missing=False),
            right.to_backend_array(allow_missing=False),
        )
        if left_ndim == 1 and right_ndim == 1:
            return result
        return wrap_layout(
            ak.contents.NumpyArray(result, backend=backend),
            behavior=behavior,
            attrs=attrs,
        )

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
        out = ak.operations.sum(product, axis=-1)
        if _is_bool(left.form) and _is_bool(right.form):
            out = out != 0
        return out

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

    if backend.name in ("cpu", "cuda"):
        out = _matmul_grouped(
            a, b, max(a_ndim, b_ndim), backend, right_is_vector=right_ndim == 1
        )
    else:
        # pack, and make the matrix dimensions variable-length, so that the
        # form matches the eager backends' result
        out = ak.operations.to_packed(_matmul_broadcast(a, b, left, right))
        out_ndim = max(a_ndim, b_ndim)
        for axis in (out_ndim - 2, out_ndim - 1):
            if axis > 0:
                out = ak.operations.from_regular(out, axis=axis)

    # Remove the dimensions that were added for vector operands.
    if left_ndim == 1:
        out = out[..., 0, :]
    if right_ndim == 1:
        out = out[..., 0]

    return wrap_layout(ak.operations.to_layout(out), behavior=behavior, attrs=attrs)


def _typetracer_regular(left, right):
    """
    The result of ``matmul`` on regular typetracer arrays: the shape that
    NumPy would give, with unknown lengths kept unknown.
    """
    left_shape, right_shape = left.shape, right.shape
    left_batch = left_shape[:-2] if len(left_shape) >= 2 else ()
    right_batch = right_shape[:-2] if len(right_shape) >= 2 else ()
    nbatch = max(len(left_batch), len(right_batch))
    shape = []
    for pos in range(nbatch):
        values = []
        for batch in (left_batch, right_batch):
            index = pos - (nbatch - len(batch))
            if index >= 0:
                values.append(batch[index])
        known = [x for x in values if x is not unknown_length and x != 1]
        if len(known) > 0:
            shape.append(known[0])
        elif any(x is unknown_length for x in values):
            shape.append(unknown_length)
        else:
            shape.append(1)
    if len(left_shape) >= 2:
        shape.append(left_shape[-2])
    if len(right_shape) >= 2:
        shape.append(right_shape[-1])
    dtype = numpy.result_type(left.dtype, right.dtype)
    return TypeTracerArray._new(dtype, tuple(shape))


_MISMATCH = (
    "matmul: the matrices' inner dimensions (columns on the left, rows on the "
    "right) must match in every entry, and batch dimensions must broadcast"
)


def _matmul_broadcast(a, b, left, right):
    """
    Matrix multiplication of batches with variable-length dimensions, written
    in terms of broadcasting::

        out[..., i, k] = sum_j a[..., i, j] * b[..., j, k]

    This works on any backend (including the typetracer), but the product
    array has ``i * j * k`` entries per matrix, so it is only used where
    :func:`_matmul_grouped` cannot be.
    """
    try:
        product = a[..., :, :, numpy.newaxis] * b[..., numpy.newaxis, :, :]
    except ValueError as err:
        raise ValueError(_MISMATCH) from err
    out = ak.operations.sum(product, axis=-2)
    if _is_bool(left.form) and _is_bool(right.form):
        out = out != 0
    return out


def _as_list_of_lists(layout):
    """
    Return ``(outer offsets, inner offsets, flat data)`` of a packed
    ``N * var * var * dtype`` layout (regular dimensions become offsets).
    """
    layout = ak.operations.to_packed(layout, highlevel=False)
    if layout.is_numpy:
        layout = layout.to_RegularArray()
    if layout.is_list or layout.is_regular:
        layout = layout.to_ListOffsetArray64(True)
    inner = layout.content
    if inner.is_numpy:
        inner = inner.to_RegularArray()
    if inner.is_list or inner.is_regular:
        inner = inner.to_ListOffsetArray64(True)
    leaf = inner.content
    if leaf.is_unknown:
        leaf = leaf.to_NumpyArray(numpy.dtype(numpy.float64), leaf.backend)
    return layout.offsets.data, inner.offsets.data, leaf.data


def _matrix_shapes(outer, inner, xp):
    """
    Number of rows and columns of each matrix, checking that each matrix is
    rectangular. A matrix with no rows has ``-1`` columns (unknown).
    """
    rows = outer[1:] - outer[:-1]
    row_lengths = inner[1:] - inner[:-1]
    has_rows = rows > 0
    cols = xp.full(len(rows), -1, dtype=xp.int64)
    cols[has_rows] = row_lengths[outer[:-1][has_rows]]
    if not bool(xp.all(row_lengths == xp.repeat(cols, rows.astype(xp.intp)))):
        raise ValueError(
            "matmul: every matrix must be rectangular (all of its rows must "
            "have the same length)"
        )
    return rows, cols


def _matmul_grouped(a, b, ndim, backend, right_is_vector=False):
    """
    Matrix multiplication of batches with variable-length dimensions on an
    eager backend: the matrices are grouped by shape, and each group is sent
    to the backend's own (batched) ``matmul``. Only one Python iteration is
    needed per distinct ``(rows, inner, columns)`` shape, not per matrix.
    """
    xp = backend.nplike._module

    # Broadcast the batch dimensions against each other, then flatten them
    # into one, remembering how to restore them.
    nbatch = ndim - 2
    if nbatch == 0:
        a, b = a[numpy.newaxis], b[numpy.newaxis]
    elif nbatch > 1:
        try:
            a, b = ak.operations.broadcast_arrays(a, b, depth_limit=nbatch)
        except ValueError as err:
            raise ValueError(_MISMATCH) from err
    elif nbatch == 1 and len(a) != len(b):
        if len(a) == 1:
            a = a[numpy.zeros(len(b), dtype=numpy.int64)]
        elif len(b) == 1:
            b = b[numpy.zeros(len(a), dtype=numpy.int64)]
        else:
            raise ValueError(_MISMATCH)
    restore = []
    for _ in range(nbatch - 1):
        restore.append(
            (
                ak.operations.num(a, axis=1),
                a.layout.is_regular or (a.layout.is_numpy and a.layout.data.ndim > 1),
            )
        )
        a = ak.operations.flatten(a, axis=1)
        b = ak.operations.flatten(b, axis=1)

    a_outer, a_inner, a_data = _as_list_of_lists(a.layout)
    b_outer, b_inner, b_data = _as_list_of_lists(b.layout)
    rows, inner_a = _matrix_shapes(a_outer, a_inner, xp)
    inner_b, cols = _matrix_shapes(b_outer, b_inner, xp)
    # a matrix with no rows on the left says nothing about its inner dimension
    known = inner_a >= 0
    if not bool(xp.all(inner_a[known] == inner_b[known])):
        raise ValueError(_MISMATCH)
    # a vector on the right is a column, even when it is empty
    cols = xp.maximum(cols, 1 if right_is_vector else 0)
    inner = inner_b

    a_start = a_inner[a_outer[:-1]]
    b_start = b_inner[b_outer[:-1]]
    out_size = rows * cols
    out_start = xp.zeros(len(rows), dtype=xp.int64)
    if len(rows) > 1:
        out_start[1:] = xp.cumsum(out_size)[:-1]
    dtype = numpy.result_type(a_data.dtype, b_data.dtype)
    out = xp.zeros(int(out_size.sum()), dtype=dtype)

    if backend.name == "cuda" and _cuda_compute_available():
        _matmul_elementwise_any_dtype(
            a_data,
            a_start,
            b_data,
            b_start,
            rows,
            inner,
            cols,
            out_start,
            out,
            xp,
            _cuda_compute_run,
        )
    else:
        _matmul_by_shape(
            a_data, a_start, b_data, b_start, rows, inner, cols, out_start, out, xp
        )

    outer_offsets = xp.zeros(len(rows) + 1, dtype=xp.int64)
    outer_offsets[1:] = xp.cumsum(rows)
    inner_offsets = xp.zeros(int(rows.sum()) + 1, dtype=xp.int64)
    inner_offsets[1:] = xp.cumsum(xp.repeat(cols, rows.astype(xp.intp)))
    result = ak.highlevel.Array(
        ak.contents.ListOffsetArray(
            ak.index.Index64(outer_offsets),
            ak.contents.ListOffsetArray(
                ak.index.Index64(inner_offsets),
                ak.contents.NumpyArray(out, backend=backend),
            ),
        )
    )

    for counts, regular in reversed(restore):
        result = ak.operations.unflatten(result, counts, axis=0)
        if regular:
            result = ak.operations.to_regular(result, axis=1)
    if nbatch == 0:
        result = result[0]
    return result


def _matmul_by_shape(
    a_data, a_start, b_data, b_start, rows, inner, cols, out_start, out, xp
):
    """
    Fill *out* by grouping the matrices by shape and sending each group to
    the backend's own batched ``matmul`` (BLAS on the CPU). There is one
    Python iteration per distinct ``(rows, inner, columns)`` shape, not per
    matrix.
    """
    # only matrices with a non-empty result need any work
    work = xp.nonzero(rows * cols > 0)[0]
    if len(work) == 0:
        return
    # one integer key per shape, so that a single stable sort groups them
    r, m, c = rows[work], inner[work], cols[work]
    span_m, span_c = int(m.max()) + 1, int(c.max()) + 1
    key = (r * span_m + m) * span_c + c
    order = xp.argsort(key, kind="stable")
    key = key[order]
    work = work[order]
    starts = [0, *(xp.nonzero(key[1:] != key[:-1])[0] + 1).tolist(), len(work)]
    for begin, end in itertools.pairwise(starts):
        first = work[begin]
        i, j, k = int(rows[first]), int(inner[first]), int(cols[first])
        if j == 0:
            continue  # zeros, as in NumPy
        group = work[begin:end]
        left = a_data[a_start[group][:, None] + xp.arange(i * j)]
        right = b_data[b_start[group][:, None] + xp.arange(j * k)]
        product = xp.matmul(left.reshape(-1, i, j), right.reshape(-1, j, k))
        out[out_start[group][:, None] + xp.arange(i * k)] = product.reshape(
            len(group), i * k
        )


def _matmul_elementwise_any_dtype(
    a_data, a_start, b_data, b_start, rows, inner, cols, out_start, out, xp, run
):
    """
    :func:`_matmul_elementwise` for any numeric *out* dtype: the device
    function works on one non-complex element type, so booleans are summed
    as integers and complex products are assembled from real ones.
    """
    dtype = out.dtype
    shape_args = (rows, inner, cols, out_start)
    if dtype.kind == "c":
        # the device function cannot hold a complex constant, so a complex
        # product is assembled from four real ones
        parts = []
        for left, right in (
            (a_data.real, b_data.real),
            (a_data.imag, b_data.imag),
            (a_data.real, b_data.imag),
            (a_data.imag, b_data.real),
        ):
            real_dtype = numpy.result_type(left.dtype, right.dtype)
            part = xp.zeros(len(out), real_dtype)
            _matmul_elementwise(
                left.astype(real_dtype),
                a_start,
                right.astype(real_dtype),
                b_start,
                *shape_args,
                part,
                xp,
                run,
            )
            parts.append(part)
        out.real[:] = parts[0] - parts[1]
        out.imag[:] = parts[2] + parts[3]
    else:
        # the device function needs one element type throughout; booleans
        # are summed as integers and compared with zero, as NumPy does
        work_dtype = numpy.int64 if dtype == numpy.bool_ else dtype
        work_out = out if work_dtype == dtype else xp.zeros(len(out), work_dtype)
        _matmul_elementwise(
            a_data.astype(work_dtype, copy=False),
            a_start,
            b_data.astype(work_dtype, copy=False),
            b_start,
            *shape_args,
            work_out,
            xp,
            run,
        )
        if work_out is not out:
            out[:] = work_out != 0


def _matmul_elementwise(
    a_data, a_start, b_data, b_start, rows, inner, cols, out_start, out, xp, run
):
    """
    Fill *out* with one dot product per output element, in a single pass
    over all matrices whatever their shapes. *run* evaluates the per-element
    function: on CUDA, it is one ``cuda.compute.unary_transform`` launch, so
    there is no host round-trip per shape (which would dominate on a GPU when
    a batch has many distinct shapes).
    """
    out_size = rows * cols
    if len(out) == 0:
        return
    # for each output element: where its row of the left matrix starts, where
    # its column of the right matrix starts, the inner length, and the stride
    # between consecutive elements of that column
    entry = xp.repeat(xp.arange(len(rows), dtype=xp.int64), out_size.astype(xp.intp))
    local = xp.arange(len(out), dtype=xp.int64) - out_start[entry]
    stride = cols[entry]
    length = inner[entry]
    left_first = a_start[entry] + (local // stride) * length
    right_first = b_start[entry] + local % stride
    run(a_data, b_data, left_first, right_first, length, stride, out)


def _cuda_compute_available() -> bool:
    try:
        from awkward._connect.cuda import _compute
    except ImportError:
        return False
    return _compute.is_available()


def _cuda_compute_run(a_data, b_data, left_first, right_first, length, stride, out):
    from awkward._connect.cuda._compute import awkward_matmul_ragged

    awkward_matmul_ragged(
        out, a_data, b_data, left_first, right_first, length, stride, len(out)
    )


def _is_bool(form) -> bool:
    while not (form.is_numpy or form.is_unknown):
        form = form.content
    return form.is_numpy and form.primitive == "bool"
