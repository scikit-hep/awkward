# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE


import awkward as ak
from awkward._backends.numpy import NumpyBackend
from awkward._dispatch import high_level_function
from awkward._layout import HighLevelContext, ensure_same_backend, maybe_posaxis
from awkward._namedaxis import (
    _get_named_axis,
    _named_axis_to_positional_axis,
)
from awkward._nplikes.jax import Jax
from awkward._nplikes.numpy_like import NumpyMetadata
from awkward._nplikes.shape import unknown_length
from awkward._nplikes.typetracer import is_unknown_scalar
from awkward._regularize import is_integer_like, regularize_axis

__all__ = ("unflatten",)

np = NumpyMetadata.instance()
numpy_backend = NumpyBackend.instance()


@high_level_function()
def unflatten(array, counts, axis=0, *, highlevel=True, behavior=None, attrs=None):
    """Returns an array with an additional level of nesting.

    An inner dimension can be unflattened by setting the `axis` parameter, but
    operations like this constrain the `counts` more tightly.

    Also note that new lists created by this function cannot cross partitions
    (which is only possible at `axis=0`, anyway).

    See also #ak.num and #ak.flatten.

    Args:
        array: Array-like data (anything #ak.to_layout recognizes).
        counts (int or array): Number of elements the new level should have.
            If an integer, the new level will be regularly sized; otherwise,
            it will consist of variable-length lists with the given lengths.
        axis (int or str): The dimension at which this operation is applied. The
            outermost dimension is `0`, followed by `1`, etc., and negative
            values count backward from the innermost: `-1` is the innermost
            dimension, `-2` is the next level up, etc.
            If a str, it is interpreted as the name of the axis which maps
            to an int if named axes are present. Named axes are attached
            to an array using #ak.with_named_axis and removed with
            #ak.without_named_axis; also see the
            [Named axes user guide](../../user-guide/how-to-array-properties-named-axis.html).
        highlevel (bool): If True, return an #ak.Array; otherwise, return
            a low-level #ak.contents.Content subclass.
        behavior (None or dict): Custom #ak.behavior for the output array, if
            high-level.
        attrs (None or dict): Custom attributes for the output array, if
            high-level.

    Returns:
        An array with an additional level of nesting. This is roughly the
        inverse of #ak.flatten, where `counts` were obtained by #ak.num (both
        with `axis=1`).

    Examples:
        For example,

        >>> original = ak.Array([[0, 1, 2], [], [3, 4], [5], [6, 7, 8, 9]])
        >>> counts = ak.num(original)
        >>> array = ak.flatten(original)
        >>> counts
        <Array [3, 0, 2, 1, 4] type='5 * int64'>
        >>> array
        <Array [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] type='10 * int64'>
        >>> ak.unflatten(array, counts)
        <Array [[0, 1, 2], [], [3, ...], [5], [6, 7, 8, 9]] type='5 * var * int64'>

        For example, we can subdivide an already divided list:

        >>> original = ak.Array([[1, 2, 3, 4], [], [5, 6, 7], [8, 9]])
        >>> ak.unflatten(original, [2, 2, 1, 2, 1, 1], axis=1).show()
        [[[1, 2], [3, 4]],
         [],
         [[5], [6, 7]],
         [[8], [9]]]

        But the counts have to add up to the lengths of those lists. We can't mix
        values from the first `[1, 2, 3, 4]` with values from the next `[5, 6, 7]`.

        >>> ak.unflatten(original, [2, 1, 2, 2, 1, 1], axis=1).show()
        ValueError: while calling
            ak.unflatten(
                array = <Array [[1, 2, 3, 4], [], ..., [8, 9]] type='4 * var * int64'>
                counts = [2, 1, 2, 2, 1, 1]
                axis = 1
                highlevel = True
                behavior = None
            )
        Error details: structure imposed by 'counts' does not fit in the array or partition at axis=1
    """
    # Dispatch
    yield array, counts

    # Implementation
    return _impl(array, counts, axis, highlevel, behavior, attrs)


def _impl(array, counts, axis, highlevel, behavior, attrs):
    with HighLevelContext(behavior=behavior, attrs=attrs) as ctx:
        layout, maybe_counts_layout = ensure_same_backend(
            ctx.unwrap(array, allow_record=False, primitive_policy="error"),
            ctx.unwrap(
                counts,
                allow_record=False,
                allow_unknown=True,
                primitive_policy="pass-through",
                string_policy="error",
            ),
        )

    # Handle named axis
    named_axis = _get_named_axis(ctx)
    # Step 1: Normalize named axis to positional axis
    axis = _named_axis_to_positional_axis(named_axis, axis)

    axis = regularize_axis(axis, none_allowed=False)

    if is_integer_like(maybe_counts_layout):
        # Regularize unknown values to unknown lengths
        if (
            is_unknown_scalar(maybe_counts_layout)
            or maybe_counts_layout is unknown_length
        ):
            counts = unknown_length
        else:
            counts = int(counts)
        current_offsets = None
    else:
        if maybe_counts_layout.is_indexed and not maybe_counts_layout.is_option:
            maybe_counts_layout = maybe_counts_layout.project()

        if maybe_counts_layout.is_option and (
            maybe_counts_layout.content.is_numpy
            or maybe_counts_layout.content.is_unknown
        ):
            mask = maybe_counts_layout.mask_as_bool(valid_when=False)
            counts = ak.operations.fill_none(
                maybe_counts_layout, 0, axis=-1, highlevel=False
            ).to_backend_array()
        elif maybe_counts_layout.is_numpy or maybe_counts_layout.is_unknown:
            counts = maybe_counts_layout.to_backend_array()
            mask = False
        else:
            raise ValueError(
                "counts must be an integer or a one-dimensional array of integers"
            )

        if counts.ndim != 1:
            raise ValueError("counts must be one-dimensional")

        if not np.issubdtype(counts.dtype, np.integer):
            raise ValueError("counts must be integers")

        current_offsets = maybe_counts_layout.backend.nplike.empty(
            counts.size + 1, dtype=np.int64
        )
        if isinstance(maybe_counts_layout.backend.nplike, Jax):
            current_offsets = current_offsets.at[0].set(0)
            current_offsets = current_offsets.at[1:].set(
                maybe_counts_layout.backend.nplike.cumsum(counts)
            )
        else:
            current_offsets[0] = 0
            maybe_counts_layout.backend.nplike.cumsum(
                counts, maybe_out=current_offsets[1:]
            )

    def unflatten_this_layout(layout):
        nonlocal current_offsets

        nplike = layout.backend.nplike

        if isinstance(counts, int) or counts is unknown_length:
            if (
                counts is not unknown_length
                and layout.length is not unknown_length
                and not 0 <= counts <= layout.length
            ):
                raise ValueError("too large counts for array or negative counts")
            out = ak.contents.RegularArray(layout, counts)

        else:
            position = (
                nplike.searchsorted(
                    current_offsets,
                    nplike.asarray([nplike.shape_item_as_index(layout.length)]),
                    side="right",
                )[0]
                - 1
            )
            if (
                current_offsets.size is not unknown_length
                and layout.length is not unknown_length
                and not is_unknown_scalar(position)
                and (
                    position >= current_offsets.size
                    or current_offsets[position] != layout.length
                )
            ):
                raise ValueError(
                    "structure imposed by 'counts' does not fit in the array or partition "
                    f"at axis={axis}"
                )

            offsets = current_offsets[: position + 1]
            current_offsets = current_offsets[position:] - nplike.shape_item_as_index(
                layout.length
            )

            out = ak.contents.ListOffsetArray(ak.index.Index64(offsets), layout)
            if not isinstance(mask, (bool, np.bool_)):
                index = ak.index.Index8(
                    nplike.asarray(mask, dtype=np.int8),
                    nplike=nplike,
                )
                out = ak.contents.ByteMaskedArray(index, out, valid_when=False)

        return out

    if axis == 0 or maybe_posaxis(layout, axis, 1) == 0:
        out = unflatten_this_layout(layout)

    else:

        def union_in_logical_order(layout, first_row_first=False):
            # For each branch, the logical rows that its rows belong to, in
            # storage order. A branch whose rows are not used exactly once is
            # projected first (this expands repeated indices); so is the branch
            # of row 0 if row 0 must come first in it (leading empty counts).
            nplike = layout.backend.nplike
            tags = layout.tags.data
            index = nplike.asarray(layout.index.data[: tags.shape[0]], dtype=np.int64)
            contents, rows = [], []
            for tag, content in enumerate(layout.contents):
                is_tag = tags == tag
                (logical,) = nplike.nonzero(is_tag)
                positions = index[logical]
                n = logical.shape[0]
                keep = content.length == n and nplike.array_equal(
                    nplike.sort(positions), nplike.arange(n, dtype=np.int64)
                )
                if keep and first_row_first and n != 0 and logical[0] == 0:
                    keep = positions[0] == 0
                if keep:
                    if isinstance(nplike, Jax):
                        logical = (
                            nplike.zeros(n, dtype=np.int64).at[positions].set(logical)
                        )
                    else:
                        inverse = nplike.empty(n, dtype=np.int64)
                        inverse[positions] = logical
                        logical = inverse
                else:
                    content = layout.project(tag).to_packed(True)
                    index = nplike.where(
                        is_tag,
                        nplike.cumsum(nplike.asarray(is_tag, dtype=np.int64)) - 1,
                        index,
                    )
                contents.append(content)
                rows.append(logical)
            return tags, index, contents, rows

        def consumed_per_row(layout, depth):
            # Mirror of `apply` below: how many items at the unflattened axis
            # each row of `layout` takes from `counts`, or None if the rows do
            # not take them as contiguous runs.
            nplike = layout.backend.nplike
            layout = layout.to_packed(False)
            if maybe_posaxis(layout, axis, depth) == depth and layout.is_list:
                offsets = layout.to_ListOffsetArray64(True).offsets.data
                return offsets[1:] - offsets[:-1]
            elif layout.is_list:
                inner = consumed_per_row(layout.content, depth + 1)
                if inner is None:
                    return None
                offsets = layout.to_ListOffsetArray64(False).offsets.data
                total = nplike.concat(
                    [nplike.zeros(1, dtype=np.int64), nplike.cumsum(inner)]
                )
                return total[offsets[1:]] - total[offsets[:-1]]
            elif layout.is_option:
                inner = consumed_per_row(layout.content, depth)
                if inner is None:
                    return None
                if layout.is_indexed:
                    index = layout.index.data
                    padded = nplike.concat([inner, nplike.zeros(1, dtype=np.int64)])
                    out = padded[nplike.where(index < 0, inner.shape[0], index)]
                else:
                    out = inner[: layout.length]
                if out.sum() != inner.sum():
                    return None
                return out
            elif layout.is_union:
                tags, new_index, contents, _ = union_in_logical_order(layout)
                parts = [consumed_per_row(c, depth) for c in contents]
                if any(p is None for p in parts):
                    return None
                starts = nplike.asarray(
                    [0] + [p.shape[0] for p in parts[:-1]], dtype=np.int64
                )
                return nplike.concat(parts)[nplike.cumsum(starts)[tags] + new_index]
            elif layout.is_record:
                parts = [consumed_per_row(c, depth) for c in layout.contents]
                if any(p is None for p in parts):
                    return None
                used = [p[: layout.length] for p in parts if p.sum() != 0]
                if len(used) > 1:
                    # Fields take their counts one after the other, not row by row.
                    return None
                return used[0] if used else nplike.zeros(layout.length, dtype=np.int64)
            else:
                return nplike.zeros(layout.length, dtype=np.int64)

        def union_rows_in_storage_order(layout):
            # True if the rows go through each branch in turn, every row of a
            # branch used once, in storage order. The branch-by-branch path
            # below then already takes the counts in row order.
            nplike = layout.backend.nplike
            tags = layout.tags.data
            index = layout.index.data
            if sum(c.length for c in layout.contents) != tags.shape[0]:
                return False
            start = 0
            for tag, content in enumerate(layout.contents):
                stop = start + content.length
                if not (
                    nplike.all(tags[start:stop] == tag)
                    and nplike.array_equal(
                        index[start:stop],
                        nplike.arange(content.length, dtype=index.dtype),
                    )
                ):
                    return False
                start = stop
            return True

        def unflatten_union_in_row_order(
            action, layout, depth, depth_context, lateral_context, options
        ):
            # Union rows take their counts in logical order, but each branch
            # is unflattened in its own storage order. Gather each row's run of
            # counts into branch order, unflatten every branch once, and keep
            # the union's tags (#4574).
            nonlocal current_offsets

            nplike = layout.backend.nplike
            leading_empty = current_offsets.size > 1 and current_offsets[1] == 0
            tags, index, contents, rows = union_in_logical_order(
                layout, first_row_first=leading_empty
            )
            parts = [consumed_per_row(c, depth) for c in contents]
            if any(p is None for p in parts):
                return None
            starts = nplike.cumsum(
                nplike.asarray([0] + [p.shape[0] for p in parts[:-1]], dtype=np.int64)
            )
            per_row = nplike.concat(parts)[starts[tags] + index]

            # Each row's run of counts; empty counts go to the row before,
            # except leading ones, which go to row 0.
            items = nplike.concat(
                [nplike.zeros(1, dtype=np.int64), nplike.cumsum(per_row)]
            )
            bounds = nplike.searchsorted(current_offsets, items, side="right") - 1
            if not nplike.array_equal(current_offsets[bounds], items):
                raise ValueError(
                    "structure imposed by 'counts' does not fit in the array or partition "
                    f"at axis={axis}"
                )
            bounds = nplike.concat([nplike.zeros(1, dtype=np.int64), bounds[1:]])
            used = int(bounds[-1])
            row_counts = current_offsets[1 : used + 1] - current_offsets[:used]
            rest = current_offsets[used:] - current_offsets[used]

            # Unflatten each branch once, with its rows' runs in storage order.
            out = []
            for content, logical in zip(contents, rows, strict=True):
                run_starts = bounds[:-1][logical]
                run_lengths = bounds[1:][logical] - run_starts
                # np.repeat casts `repeats` to np.intp with the 'safe' rule,
                # which refuses int64 where np.intp is int32.
                gather = nplike.repeat(
                    run_starts - (nplike.cumsum(run_lengths) - run_lengths),
                    nplike.astype(run_lengths, np.intp),
                ) + nplike.arange(int(run_lengths.sum()), dtype=np.int64)
                current_offsets = nplike.concat(
                    [
                        nplike.zeros(1, dtype=np.int64),
                        nplike.cumsum(row_counts[gather]),
                    ]
                )
                out.append(
                    content._recursively_apply(
                        action, depth, depth_context, lateral_context, options
                    )
                )
                if current_offsets.size != 1:
                    raise ValueError(
                        "structure imposed by 'counts' does not fit in the array or partition "
                        f"at axis={axis}"
                    )
            current_offsets = rest

            return ak.contents.UnionArray(
                ak.index.Index8(tags, nplike=nplike),
                ak.index.Index64(index, nplike=nplike),
                out,
                parameters=layout.parameters,
            )

        def recursively_apply_to_content(
            action, layout, depth, depth_context, lateral_context, options, **kwargs
        ):
            if (
                layout.is_union
                and current_offsets is not None
                and isinstance(mask, (bool, np.bool_))
                and layout.backend.nplike.known_data
                and layout.length != 0
                and not union_rows_in_storage_order(layout)
            ):
                out = unflatten_union_in_row_order(
                    action, layout, depth, depth_context, lateral_context, options
                )
                if out is not None:
                    return out

            if layout.is_list or layout.is_option:
                return layout.copy(
                    content=layout.content._recursively_apply(
                        action,
                        depth + 1 if layout.is_list else depth,
                        depth_context,
                        lateral_context,
                        options,
                    )
                )
            elif layout.is_union or layout.is_record:
                return layout.copy(
                    contents=[
                        c._recursively_apply(
                            action,
                            depth,
                            depth_context,
                            lateral_context,
                            options,
                        )
                        for c in layout.contents
                    ]
                )
            elif layout.is_numpy or layout.is_unknown:
                return layout
            else:
                raise AssertionError

        def apply(layout, depth, backend, **kwargs):
            layout = layout.to_packed(False)

            posaxis = maybe_posaxis(layout, axis, depth)
            if posaxis == depth and layout.is_list:
                # We are one *above* the level where we want to apply this.
                listoffsetarray = layout.to_ListOffsetArray64(True)
                outeroffsets = listoffsetarray.offsets

                content = unflatten_this_layout(
                    listoffsetarray.content[: outeroffsets[-1]]
                )
                if isinstance(content, ak.contents.ByteMaskedArray):
                    inneroffsets = content.content.offsets
                elif isinstance(content, ak.contents.RegularArray):
                    inneroffsets = content.to_ListOffsetArray64(True).offsets
                else:
                    inneroffsets = content.offsets

                positions = (
                    backend.nplike.searchsorted(
                        inneroffsets.data, outeroffsets.data, side="right"
                    )
                    - 1
                )
                if backend.nplike.known_data and not backend.nplike.array_equal(
                    inneroffsets.data[positions], outeroffsets.data
                ):
                    raise ValueError(
                        "structure imposed by 'counts' does not fit in the array or partition "
                        f"at axis={axis}"
                    )
                positions[0] = 0

                return ak.contents.ListOffsetArray(ak.index.Index64(positions), content)
            else:
                return recursively_apply_to_content(apply, layout, depth, **kwargs)

        try:
            out = ak._do.recursively_apply(layout, apply)
        finally:
            # `apply` refers to itself through its closure: drop it so that this
            # function and its closure are freed now, not by the cyclic GC
            del apply

    if (
        current_offsets is not None
        and current_offsets.size is not unknown_length
        and not (current_offsets.size == 1 and current_offsets[0] == 0)
    ):
        raise ValueError(
            "structure imposed by 'counts' does not fit in the array or partition "
            f"at axis={axis}"
        )

    wrapped_out = ctx.wrap(
        out,
        highlevel=highlevel,
    )

    # Step 2: propagate named axis from input to output,
    #   use strategy "remove all" (see: awkward._namedaxis)
    return ak.operations.ak_without_named_axis._impl(
        wrapped_out,
        highlevel=highlevel,
        behavior=ctx.behavior,
        attrs=ctx.attrs,
    )
