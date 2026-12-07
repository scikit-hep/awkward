# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE


import awkward as ak
from awkward._dispatch import high_level_function
from awkward._layout import HighLevelContext
from awkward._nplikes.numpy_like import NumpyMetadata

__all__ = ("to_packed",)

np = NumpyMetadata.instance()


@high_level_function()
def to_packed(
    array,
    *,
    drop_unused_options=False,
    highlevel=True,
    behavior=None,
    attrs=None,
):
    """Packs an array's inner structure and materializes its virtual buffers.

    - #ak.contents.NumpyArray becomes C-contiguous (if it isn't already)
    - #ak.contents.RegularArray trims unreachable content
    - #ak.contents.ListArray becomes #ak.contents.ListOffsetArray, making all list data contiguous
    - #ak.contents.ListOffsetArray starts at `offsets[0] == 0`, trimming unreachable content
    - #ak.contents.RecordArray trims unreachable contents
    - #ak.contents.IndexedArray gets projected
    - #ak.contents.IndexedOptionArray remains an #ak.contents.IndexedOptionArray (with simplified `index`)
      if it contains records, becomes #ak.contents.ByteMaskedArray otherwise
    - #ak.contents.ByteMaskedArray becomes an #ak.contents.IndexedOptionArray if it contains records,
      stays a #ak.contents.ByteMaskedArray otherwise
    - #ak.contents.BitMaskedArray becomes an #ak.contents.IndexedOptionArray if it contains records,
      stays a #ak.contents.BitMaskedArray otherwise
    - #ak.contents.UnionArray gets projected contents
    - #ak.record.Record becomes a record over a single-item #ak.contents.RecordArray

    If `drop_unused_options=True`, every option-type node (#ak.contents.IndexedOptionArray,
    #ak.contents.ByteMaskedArray, #ak.contents.BitMaskedArray, #ak.contents.UnmaskedArray)
    that has no missing values is replaced by its content, so its #ak.types.OptionType
    is removed from the type. Parameters of a removed option node, such as
    `__array__: "categorical"`, are kept. Option-type nodes that do contain missing
    values are kept. The removal happens before packing, so the output is packed.
    Because the result then depends on the values in the array, not only on its type,
    this option is off by default and cannot be used on arrays whose data are not known
    (such as typetracer-backed arrays). To remove missing values and their option type
    in all cases, use #ak.drop_none.

    Performing these operations will minimize the output size of data sent to
    #ak.to_buffers (though conversions through Arrow, #ak.to_arrow and
    #ak.to_parquet, do not need this because packing is part of that conversion).

    See also #ak.to_buffers.

    Args:
        array: Array-like data (anything #ak.to_layout recognizes).
        drop_unused_options (bool): If True, remove the option type from every
            node that has no missing values.
        highlevel (bool): If True, return an #ak.Array; otherwise, return
            a low-level #ak.contents.Content subclass.
        behavior (None or dict): Custom #ak.behavior for the output array, if
            high-level.
        attrs (None or dict): Custom attributes for the output array, if
            high-level.

    Returns:
        An array with the same type and values as the input,
        with all virtual buffers materialized (see #ak.materialize) and inner structures packed.
        If `drop_unused_options=True`, the type can lose option types that have no
        missing values.

    Examples:
        >>> a = ak.Array([[1, 2, 3], [], [4, 5], [6], [7, 8, 9, 10]])
        >>> b = a[::-1]
        >>> b.layout
        <ListArray len='5'>
            <starts><Index dtype='int64' len='5'>
                [6 5 3 3 0]
            </Index></starts>
            <stops><Index dtype='int64' len='5'>
                [10  6  5  3  3]
            </Index></stops>
            <content><NumpyArray dtype='int64' len='10'>
                [ 1  2  3  4  5  6  7  8  9 10]
            </NumpyArray></content>
        </ListArray>

        >>> c = ak.to_packed(b)
        >>> c.layout
        <ListOffsetArray len='5'>
            <offsets><Index dtype='int64' len='6'>[ 0  4  5  7  7 10]</Index></offsets>
            <content><NumpyArray dtype='int64' len='10'>
                [ 7  8  9 10  6  4  5  1  2  3]
            </NumpyArray></content>
        </ListOffsetArray>
    """
    # Dispatch
    yield (array,)

    # Implementation
    return _impl(array, highlevel, behavior, attrs, drop_unused_options)


def _drop_unused_options(layout):
    def action(layout, **kwargs):
        if layout.is_option:
            nplike = layout.backend.nplike
            if not nplike.known_data:
                raise TypeError(
                    "ak.to_packed with drop_unused_options=True depends on the values "
                    "in the array, so it cannot be used on an array whose data are not "
                    "known (such as a typetracer-backed array)"
                )
            if not nplike.any(layout.mask_as_bool(valid_when=False)):
                # An IndexedArray keeps the option node's parameters (such as
                # categorical) and is projected later by to_packed.
                option = layout.to_IndexedOptionArray64()
                out = ak.contents.IndexedArray(
                    ak.index.Index64(option.index.data),
                    option.content,
                    parameters=option._parameters,
                )
                return ak._do.recursively_apply(out, action)

    return ak._do.recursively_apply(layout, action)


def _impl(array, highlevel, behavior, attrs, drop_unused_options=False):
    with HighLevelContext(behavior=behavior, attrs=attrs) as ctx:
        layout = ctx.unwrap(array, allow_record=True, primitive_policy="error")
    if drop_unused_options:
        if isinstance(layout, ak.record.Record):
            # only check the fields of this record, not the whole array
            layout = layout.to_packed()
        layout = _drop_unused_options(layout)
    out = layout.to_packed()
    return ctx.wrap(out, highlevel=highlevel)
