# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE


import awkward as ak
from awkward._backends.backend import Backend, KernelKeyType
from awkward._backends.dispatch import register_backend
from awkward._kernels import CudaComputeKernel, NumpyKernel
from awkward._nplikes.array_like import ArrayLike
from awkward._nplikes.cupy import Cupy
from awkward._nplikes.numpy import Numpy
from awkward._nplikes.numpy_like import NumpyMetadata
from awkward._nplikes.shape import ShapeItem
from awkward._typing import Final

np = NumpyMetadata.instance()
numpy = Numpy.instance()


@register_backend(Cupy)  # type: ignore[type-abstract]
class CupyBackend(Backend):
    name: Final[str] = "cuda"
    supports_fused_centered_sumofsquares = True

    _cupy: Cupy

    @property
    def nplike(self) -> Cupy:
        return self._cupy

    def __init__(self):
        super().__init__()
        self._cupy = Cupy.instance()

    def validate_carry(
        self, where: ArrayLike, length: ShapeItem, copied: bool
    ) -> tuple[ArrayLike, bool]:
        from awkward._connect.cuda._regular_carry_validation import validate_carry

        return validate_carry(where, length, copied)

    def simplify_index(self, result, index, inner):
        from awkward._connect.cuda._index_guard import simplify_index

        return simplify_index(self, result, index, inner)

    def regularize_list_offsets(self, offsets, content):
        from awkward._connect.cuda._listoffset_boundary import regular_shape

        size, start, stop = regular_shape(self, offsets)
        return content._getitem_range(start, stop), size

    def drop_none_offsets(self, result, offsets, none_indexes):
        from awkward._connect.cuda._listoffset_boundary import drop_none_offsets

        return drop_none_offsets(self, result, offsets, none_indexes)

    def reduce_regular(
        self,
        content,
        reducer,
        negaxis,
        starts,
        shifts,
        offsets,
        outlength,
        mask,
        keepdims,
        behavior,
        *,
        size,
    ):
        from awkward._connect.cuda._segment_hint import regular_segment_size

        if content.is_numpy and content.purelist_depth == 1:
            with regular_segment_size(offsets.data, outlength, size):
                return content._reduce_next(
                    reducer,
                    negaxis,
                    starts,
                    shifts,
                    offsets,
                    outlength,
                    mask,
                    keepdims,
                    behavior,
                )
        return super().reduce_regular(
            content,
            reducer,
            negaxis,
            starts,
            shifts,
            offsets,
            outlength,
            mask,
            keepdims,
            behavior,
            size=size,
        )

    def prepare_union_offsets(self, offsetsraws):
        return offsetsraws

    def nonzero_list(self, mask_data, offsets, length):
        nplike = self.nplike
        cumsum = nplike.empty(mask_data.shape[0] + 1, dtype=np.int64)
        cumsum[0] = 0
        nplike.cumsum(mask_data, maybe_out=cumsum[1:])
        item_offsets = nplike.asarray(offsets.data)
        nextoffsets_data = cumsum[item_offsets]
        nextoffsets = ak.index.Index(nextoffsets_data)
        (selected,) = nplike.nonzero(mask_data)
        # repeat needs index-sized counts, including on 32-bit platforms.
        counts = nplike.astype(
            nextoffsets_data[1:] - nextoffsets_data[:-1], dtype=np.intp, copy=False
        )
        nextcontent = selected - nplike.repeat(item_offsets[:-1], counts)
        return nextoffsets, nextcontent

    def format_slice(self, slicer):
        from awkward._errors import _cuda_argument

        return _cuda_argument(slicer)

    def _new_kernel(self, index: KernelKeyType) -> CudaComputeKernel | NumpyKernel:
        from awkward._connect import cuda
        from awkward._connect.cuda import _compute as cuda_compute
        from awkward._connect.cuda._kernel_signatures import kernel_signatures

        kernel_name = index[0] if index else ""

        cuda.import_cupy("Awkward Arrays with CUDA")
        if index not in kernel_signatures:
            raise KeyError(index)

        if self._supports_cuda_compute(kernel_name):
            if cuda_compute.is_available():
                compute_impl = self._get_cuda_compute_impl(kernel_name)
                if compute_impl is not None:
                    return CudaComputeKernel(compute_impl, index)
            else:
                raise NotImplementedError(
                    f"Operation '{kernel_name}' requires cuda.compute but it is not available."
                )

        raise AssertionError(
            f"Operation '{kernel_name}' is not supported on CUDA backend."
        )

    # ---------------------------------------------------------
    # CUDA compute support table
    # ---------------------------------------------------------
    def _supports_cuda_compute(self, kernel_name: str) -> bool:
        return kernel_name in (
            "awkward_RegularArray_combinations_64",
            "awkward_RegularArray_getitem_next_array_regularize",
            "awkward_RegularArray_reduce_local_nextparents_64",
            "awkward_IndexedArray_simplify",
            # ListArray
            "awkward_ListArray_validity",
            "awkward_ListArray_getitem_next_at",
            "awkward_ListArray_getitem_next_array",
            "awkward_ListArray_getitem_next_array_advanced",
            "awkward_ListArray_getitem_jagged_expand",
            "awkward_ListArray_getitem_jagged_apply",
            "awkward_ListArray_getitem_jagged_shrink",
            "awkward_ListArray_rpad_axis1",
            "awkward_ListArray_getitem_next_range_spreadadvanced",
            "awkward_ListArray_getitem_next_range",
            "awkward_ListOffsetArray_flatten_offsets",
            "awkward_ListOffsetArray_toRegularArray",
            "awkward_ListOffsetArray_rpad_axis1",
            "awkward_ListOffsetArray_drop_none_indexes",
            "awkward_ListOffsetArray_reduce_nonlocal_nextshifts_64",
            "awkward_ListOffsetArray_reduce_nonlocal_outstartsstops_64",
            # core reducers
            "awkward_reduce_sum",
            "awkward_reduce_sumofsquares",
            "awkward_reduce_centered_sumofsquares",
            "awkward_reduce_sumofpowers",
            "awkward_reduce_sum_bool",
            "awkward_reduce_sum_bool_complex",
            "awkward_reduce_sum_bool_complex64_64",  # alias → _bool_complex
            "awkward_reduce_sum_bool_complex128_64",  # alias → _bool_complex
            "awkward_reduce_sum_int32_bool_64",
            "awkward_reduce_sum_int64_bool_64",
            "awkward_reduce_sum_complex",
            "awkward_reduce_max",
            "awkward_reduce_max_complex",
            "awkward_reduce_min",
            "awkward_reduce_min_complex",
            "awkward_reduce_prod",
            "awkward_reduce_prod_bool",
            "awkward_reduce_prod_complex",
            "awkward_reduce_prod_bool_complex",
            "awkward_reduce_argmax",
            "awkward_reduce_argmax_complex",
            "awkward_reduce_argmin",
            "awkward_reduce_argmin_complex",
            "awkward_reduce_count_64",
            "awkward_reduce_countnonzero",
            "awkward_NumpyArray_reduce_adjust_starts_shifts_64",
            "awkward_NumpyArray_reduce_mask_ByteMaskedArray_64",
            "awkward_localindex",
            "awkward_IndexedArray_overlay_mask",
            "awkward_IndexedArray_reduce_next_64",
            "awkward_IndexedArray_reduce_next_nonlocal_nextshifts_64",
            "awkward_ByteMaskedArray_getitem_nextcarry",
            "awkward_ByteMaskedArray_numnull",
            "awkward_RegularArray_getitem_jagged_expand",
            "awkward_UnionArray_simplify_one",
            "awkward_ListArray_broadcast_tooffsets",
            "awkward_ListArray_localindex",
            "awkward_ListArray_compact_offsets",
            "awkward_ListArray_combinations_length",
            "awkward_ListArray_combinations",
            "awkward_reduce_countnonzero_complex",
            # indexing / structure
            "awkward_missing_repeat",
            "awkward_index_rpad_and_clip_axis0",
            "awkward_RegularArray_localindex",
            "awkward_RegularArray_getitem_next_range_spreadadvanced",
            "awkward_RegularArray_getitem_next_range",
            "awkward_RegularArray_getitem_next_array_advanced",
            "awkward_RegularArray_getitem_next_array",
            "awkward_index_rpad_and_clip_axis1",
            # sort
            "awkward_ListOffsetArray_argsort_strings",
            "awkward_NumpyArray_sort_asstrings_uint8",
            "awkward_sort",
            "awkward_argsort",
            # uniqueness
            "awkward_IndexedArray_unique_next_index_and_offsets_64",
            "awkward_NumpyArray_unique_strings",
            "awkward_unique_offsets",
            "awkward_unique_ranges",
            "awkward_unique_ranges_bool",
            # other kernels
            "awkward_RegularArray_getitem_carry",
            "awkward_NumpyArray_subrange_equal",
            "awkward_NumpyArray_pad_zero_to_length",
            "awkward_NumpyArray_subrange_equal_bool",
            "awkward_MaskedArray_getitem_next_jagged_project",
            "awkward_RegularArray_rpad_and_clip_axis1",
            "awkward_RegularArray_getitem_next_at",
            "awkward_ListOffsetArray_rpad_length_axis1",
            "awkward_ListOffsetArray_rpad_and_clip_axis1",
            "awkward_ListOffsetArray_reduce_nonlocal_maxcount_offsetscopy_64",
            "awkward_ListOffsetArray_reduce_nonlocal_preparenext_64",
            "awkward_ListOffsetArray_local_preparenext_64",
            "awkward_ListArray_rpad_and_clip_length_axis1",
            "awkward_ListArray_min_range",
            "awkward_ListArray_getitem_next_range_counts",
            "awkward_ListArray_getitem_next_range_carrylength",
            "awkward_ListArray_fill",
            "awkward_IndexedOptionArray_rpad_and_clip_mask_axis1",
            "awkward_IndexedArray_validity",
            "awkward_IndexedArray_reduce_next_nonlocal_nextshifts_fromshifts_64",
            "awkward_IndexedArray_reduce_next_fix_offsets_64",
            "awkward_IndexedArray_ranges_next_64",
            "awkward_IndexedArray_ranges_carry_next_64",
            "awkward_IndexedArray_flatten_nextcarry",
            "awkward_IndexedArray_numnull",
            "awkward_IndexedArray_numnull_unique_64",
            "awkward_IndexedArray_numnull_parents",
            "awkward_ListArray_getitem_jagged_carrylen",
            "awkward_ListArray_getitem_jagged_descend",
            "awkward_ListArray_getitem_jagged_numvalid",
            "awkward_IndexedArray_getitem_nextcarry_outindex",
            "awkward_IndexedArray_getitem_nextcarry",
            "awkward_IndexedArray_flatten_none2empty",
            "awkward_Index_nones_as_index",
            "awkward_Content_getitem_next_missing_jagged_getmaskstartstop",
            "awkward_ByteMaskedArray_toIndexedOptionArray",
            "awkward_ByteMaskedArray_reduce_next_nonlocal_nextshifts_64",
            "awkward_ByteMaskedArray_reduce_next_nonlocal_nextshifts_fromshifts_64",
            "awkward_ByteMaskedArray_overlay_mask",
            "awkward_ByteMaskedArray_getitem_nextcarry_outindex",
            "awkward_BitMaskedArray_to_IndexedOptionArray",
            "awkward_BitMaskedArray_to_ByteMaskedArray",
            "awkward_NumpyArray_rearrange_shifted",
            "awkward_ByteMaskedArray_reduce_next_64",
            "awkward_NumpyArray_reduce_adjust_starts_64",
            "awkward_RegularArray_reduce_nonlocal_preparenext_64",
            "awkward_IndexedArray_fill",
            "awkward_IndexedArray_fill_count",
            "awkward_IndexedArray_index_of_nulls",
            "awkward_IndexedArray_local_preparenext_64",
            "awkward_NumpyArray_prepare_utf8_to_utf32_padded",
            "awkward_NumpyArray_utf8_to_utf32_padded",
            "awkward_UnionArray_flatten_length",
            "awkward_UnionArray_flatten_combine",
            "awkward_UnionArray_nestedfill_tags_index",
            "awkward_UnionArray_fillindex",
            "awkward_UnionArray_fillindex_count",
            "awkward_UnionArray_fillna",
            "awkward_UnionArray_filltags",
            "awkward_UnionArray_filltags_const",
            "awkward_UnionArray_project",
            "awkward_UnionArray_regular_index",
            "awkward_UnionArray_regular_index_getsize",
            "awkward_UnionArray_simplify",
            "awkward_UnionArray_validity",
        )

    # ---------------------------------------------------------
    # CUDA compute dispatch table
    # ---------------------------------------------------------
    def _get_cuda_compute_impl(self, kernel_name: str):
        from awkward._connect.cuda import _compute as cuda_compute

        return {
            "awkward_IndexedArray_simplify": cuda_compute.awkward_IndexedArray_simplify,
            "awkward_ListArray_validity": cuda_compute.awkward_ListArray_validity,
            "awkward_ListArray_getitem_next_at": cuda_compute.awkward_ListArray_getitem_next_at,
            "awkward_ListArray_getitem_next_array": cuda_compute.awkward_ListArray_getitem_next_array,
            "awkward_ListArray_getitem_next_array_advanced": cuda_compute.awkward_ListArray_getitem_next_array_advanced,
            "awkward_ListArray_getitem_jagged_expand": cuda_compute.awkward_ListArray_getitem_jagged_expand,
            "awkward_ListArray_getitem_jagged_apply": cuda_compute.awkward_ListArray_getitem_jagged_apply,
            "awkward_ListArray_getitem_jagged_shrink": cuda_compute.awkward_ListArray_getitem_jagged_shrink,
            "awkward_ListArray_rpad_axis1": cuda_compute.awkward_ListArray_rpad_axis1,
            "awkward_ListArray_getitem_next_range_spreadadvanced": cuda_compute.awkward_ListArray_getitem_next_range_spreadadvanced,
            "awkward_ListArray_getitem_next_range": cuda_compute.awkward_ListArray_getitem_next_range,
            "awkward_ListOffsetArray_flatten_offsets": cuda_compute.awkward_ListOffsetArray_flatten_offsets,
            "awkward_ListOffsetArray_toRegularArray": cuda_compute.awkward_ListOffsetArray_toRegularArray,
            "awkward_ListOffsetArray_rpad_axis1": cuda_compute.awkward_ListOffsetArray_rpad_axis1,
            "awkward_ListOffsetArray_drop_none_indexes": cuda_compute.awkward_ListOffsetArray_drop_none_indexes,
            "awkward_ListOffsetArray_reduce_nonlocal_nextshifts_64": cuda_compute.awkward_ListOffsetArray_reduce_nonlocal_nextshifts_64,
            "awkward_ListOffsetArray_reduce_nonlocal_outstartsstops_64": cuda_compute.awkward_ListOffsetArray_reduce_nonlocal_outstartsstops_64,
            "awkward_IndexedArray_unique_next_index_and_offsets_64": cuda_compute.awkward_IndexedArray_unique_next_index_and_offsets_64,
            "awkward_NumpyArray_unique_strings": cuda_compute.awkward_NumpyArray_unique_strings,
            "awkward_unique_offsets": cuda_compute.awkward_unique_offsets,
            "awkward_unique_ranges": cuda_compute.awkward_unique_ranges,
            "awkward_unique_ranges_bool": cuda_compute.awkward_unique_ranges_bool,
            "awkward_ListOffsetArray_argsort_strings": cuda_compute.awkward_ListOffsetArray_argsort_strings,
            "awkward_NumpyArray_sort_asstrings_uint8": cuda_compute.awkward_NumpyArray_sort_asstrings_uint8,
            "awkward_RegularArray_combinations_64": cuda_compute.awkward_RegularArray_combinations_64,
            "awkward_RegularArray_getitem_next_array_regularize": cuda_compute.awkward_RegularArray_getitem_next_array_regularize,
            "awkward_RegularArray_reduce_local_nextparents_64": cuda_compute.awkward_RegularArray_reduce_local_nextparents_64,
            "awkward_sort": cuda_compute.segmented_sort,
            "awkward_argsort": cuda_compute.segmented_argsort,
            "awkward_reduce_sum": cuda_compute.awkward_reduce_sum,
            "awkward_reduce_sumofsquares": cuda_compute.awkward_reduce_sumofsquares,
            "awkward_reduce_centered_sumofsquares": cuda_compute.awkward_reduce_centered_sumofsquares,
            "awkward_reduce_sumofpowers": cuda_compute.awkward_reduce_sumofpowers,
            "awkward_reduce_sum_bool": cuda_compute.awkward_reduce_sum_bool,
            "awkward_reduce_sum_int32_bool_64": cuda_compute.awkward_reduce_sum_int32_bool_64,
            "awkward_reduce_sum_int64_bool_64": cuda_compute.awkward_reduce_sum_int64_bool_64,
            "awkward_reduce_sum_complex": cuda_compute.awkward_reduce_sum_complex,
            "awkward_reduce_sum_bool_complex": cuda_compute.awkward_reduce_sum_bool_complex,
            "awkward_reduce_sum_bool_complex64_64": cuda_compute.awkward_reduce_sum_bool_complex,
            "awkward_reduce_sum_bool_complex128_64": cuda_compute.awkward_reduce_sum_bool_complex,
            "awkward_reduce_max": cuda_compute.awkward_reduce_max,
            "awkward_reduce_max_complex": cuda_compute.awkward_reduce_max_complex,
            "awkward_reduce_min": cuda_compute.awkward_reduce_min,
            "awkward_reduce_min_complex": cuda_compute.awkward_reduce_min_complex,
            "awkward_reduce_prod": cuda_compute.awkward_reduce_prod,
            "awkward_reduce_prod_bool": cuda_compute.awkward_reduce_prod_bool,
            "awkward_reduce_prod_complex": cuda_compute.awkward_reduce_prod_complex,
            "awkward_reduce_prod_bool_complex": cuda_compute.awkward_reduce_prod_bool_complex,
            "awkward_reduce_argmax": cuda_compute.awkward_reduce_argmax,
            "awkward_reduce_argmax_complex": cuda_compute.awkward_reduce_argmax_complex,
            "awkward_reduce_argmin": cuda_compute.awkward_reduce_argmin,
            "awkward_reduce_argmin_complex": cuda_compute.awkward_reduce_argmin_complex,
            "awkward_reduce_count_64": cuda_compute.awkward_reduce_count_64,
            "awkward_reduce_countnonzero": cuda_compute.awkward_reduce_countnonzero,
            "awkward_reduce_countnonzero_complex": cuda_compute.awkward_reduce_countnonzero_complex,
            "awkward_NumpyArray_reduce_adjust_starts_shifts_64": cuda_compute.awkward_NumpyArray_reduce_adjust_starts_shifts_64,
            "awkward_NumpyArray_reduce_mask_ByteMaskedArray_64": cuda_compute.awkward_NumpyArray_reduce_mask_ByteMaskedArray_64,
            "awkward_localindex": cuda_compute.awkward_localindex,
            "awkward_missing_repeat": cuda_compute.awkward_missing_repeat,
            "awkward_index_rpad_and_clip_axis0": cuda_compute.awkward_index_rpad_and_clip_axis0,
            "awkward_index_rpad_and_clip_axis1": cuda_compute.awkward_index_rpad_and_clip_axis1,
            "awkward_IndexedArray_overlay_mask": cuda_compute.awkward_IndexedArray_overlay_mask,
            "awkward_IndexedArray_reduce_next_64": cuda_compute.awkward_IndexedArray_reduce_next_64,
            "awkward_IndexedArray_reduce_next_nonlocal_nextshifts_64": cuda_compute.awkward_IndexedArray_reduce_next_nonlocal_nextshifts_64,
            "awkward_ByteMaskedArray_getitem_nextcarry": cuda_compute.awkward_ByteMaskedArray_getitem_nextcarry,
            "awkward_ByteMaskedArray_numnull": cuda_compute.awkward_ByteMaskedArray_numnull,
            "awkward_RegularArray_getitem_jagged_expand": cuda_compute.awkward_RegularArray_getitem_jagged_expand,
            "awkward_UnionArray_simplify_one": cuda_compute.awkward_UnionArray_simplify_one,
            "awkward_ListArray_broadcast_tooffsets": cuda_compute.awkward_ListArray_broadcast_tooffsets,
            "awkward_ListArray_localindex": cuda_compute.awkward_ListArray_localindex,
            "awkward_ListArray_compact_offsets": cuda_compute.awkward_ListArray_compact_offsets,
            "awkward_ListArray_combinations_length": cuda_compute.awkward_ListArray_combinations_length,
            "awkward_ListArray_combinations": cuda_compute.awkward_ListArray_combinations,
            # indexing / structure
            "awkward_RegularArray_localindex": cuda_compute.awkward_RegularArray_localindex,
            "awkward_RegularArray_getitem_next_range_spreadadvanced": cuda_compute.awkward_RegularArray_getitem_next_range_spreadadvanced,
            "awkward_RegularArray_getitem_next_range": cuda_compute.awkward_RegularArray_getitem_next_range,
            "awkward_RegularArray_getitem_next_array_advanced": cuda_compute.awkward_RegularArray_getitem_next_array_advanced,
            "awkward_RegularArray_getitem_next_array": cuda_compute.awkward_RegularArray_getitem_next_array,
            "awkward_RegularArray_getitem_carry": cuda_compute.awkward_RegularArray_getitem_carry,
            "awkward_RegularArray_rpad_and_clip_axis1": cuda_compute.awkward_RegularArray_rpad_and_clip_axis1,
            "awkward_RegularArray_getitem_next_at": cuda_compute.awkward_RegularArray_getitem_next_at,
            "awkward_NumpyArray_subrange_equal": cuda_compute.awkward_NumpyArray_subrange_equal,
            "awkward_NumpyArray_pad_zero_to_length": cuda_compute.awkward_NumpyArray_pad_zero_to_length,
            "awkward_NumpyArray_subrange_equal_bool": cuda_compute.awkward_NumpyArray_subrange_equal_bool,
            "awkward_MaskedArray_getitem_next_jagged_project": cuda_compute.awkward_MaskedArray_getitem_next_jagged_project,
            "awkward_ListOffsetArray_rpad_length_axis1": cuda_compute.awkward_ListOffsetArray_rpad_length_axis1,
            "awkward_ListOffsetArray_rpad_and_clip_axis1": cuda_compute.awkward_ListOffsetArray_rpad_and_clip_axis1,
            "awkward_ListOffsetArray_reduce_nonlocal_maxcount_offsetscopy_64": cuda_compute.awkward_ListOffsetArray_reduce_nonlocal_maxcount_offsetscopy_64,
            "awkward_ListOffsetArray_reduce_nonlocal_preparenext_64": cuda_compute.awkward_ListOffsetArray_reduce_nonlocal_preparenext_64,
            "awkward_ListOffsetArray_local_preparenext_64": cuda_compute.awkward_ListOffsetArray_local_preparenext_64,
            "awkward_ListArray_rpad_and_clip_length_axis1": cuda_compute.awkward_ListArray_rpad_and_clip_length_axis1,
            "awkward_ListArray_min_range": cuda_compute.awkward_ListArray_min_range,
            "awkward_ListArray_getitem_next_range_counts": cuda_compute.awkward_ListArray_getitem_next_range_counts,
            "awkward_ListArray_getitem_next_range_carrylength": cuda_compute.awkward_ListArray_getitem_next_range_carrylength,
            "awkward_ListArray_fill": cuda_compute.awkward_ListArray_fill,
            "awkward_IndexedOptionArray_rpad_and_clip_mask_axis1": cuda_compute.awkward_IndexedOptionArray_rpad_and_clip_mask_axis1,
            "awkward_IndexedArray_validity": cuda_compute.awkward_IndexedArray_validity,
            "awkward_IndexedArray_reduce_next_nonlocal_nextshifts_fromshifts_64": cuda_compute.awkward_IndexedArray_reduce_next_nonlocal_nextshifts_fromshifts_64,
            "awkward_IndexedArray_reduce_next_fix_offsets_64": cuda_compute.awkward_IndexedArray_reduce_next_fix_offsets_64,
            "awkward_IndexedArray_ranges_next_64": cuda_compute.awkward_IndexedArray_ranges_next_64,
            "awkward_IndexedArray_ranges_carry_next_64": cuda_compute.awkward_IndexedArray_ranges_carry_next_64,
            "awkward_IndexedArray_flatten_nextcarry": cuda_compute.awkward_IndexedArray_flatten_nextcarry,
            "awkward_IndexedArray_numnull": cuda_compute.awkward_IndexedArray_numnull,
            "awkward_IndexedArray_numnull_unique_64": cuda_compute.awkward_IndexedArray_numnull_unique_64,
            "awkward_IndexedArray_numnull_parents": cuda_compute.awkward_IndexedArray_numnull_parents,
            "awkward_ListArray_getitem_jagged_carrylen": cuda_compute.awkward_ListArray_getitem_jagged_carrylen,
            "awkward_ListArray_getitem_jagged_descend": cuda_compute.awkward_ListArray_getitem_jagged_descend,
            "awkward_ListArray_getitem_jagged_numvalid": cuda_compute.awkward_ListArray_getitem_jagged_numvalid,
            "awkward_IndexedArray_getitem_nextcarry_outindex": cuda_compute.awkward_IndexedArray_getitem_nextcarry_outindex,
            "awkward_IndexedArray_getitem_nextcarry": cuda_compute.awkward_IndexedArray_getitem_nextcarry,
            "awkward_IndexedArray_flatten_none2empty": cuda_compute.awkward_IndexedArray_flatten_none2empty,
            "awkward_Index_nones_as_index": cuda_compute.awkward_Index_nones_as_index,
            "awkward_Content_getitem_next_missing_jagged_getmaskstartstop": cuda_compute.awkward_Content_getitem_next_missing_jagged_getmaskstartstop,
            "awkward_ByteMaskedArray_toIndexedOptionArray": cuda_compute.awkward_ByteMaskedArray_toIndexedOptionArray,
            "awkward_ByteMaskedArray_reduce_next_nonlocal_nextshifts_64": cuda_compute.awkward_ByteMaskedArray_reduce_next_nonlocal_nextshifts_64,
            "awkward_ByteMaskedArray_reduce_next_nonlocal_nextshifts_fromshifts_64": cuda_compute.awkward_ByteMaskedArray_reduce_next_nonlocal_nextshifts_fromshifts_64,
            "awkward_ByteMaskedArray_overlay_mask": cuda_compute.awkward_ByteMaskedArray_overlay_mask,
            "awkward_ByteMaskedArray_getitem_nextcarry_outindex": cuda_compute.awkward_ByteMaskedArray_getitem_nextcarry_outindex,
            "awkward_BitMaskedArray_to_IndexedOptionArray": cuda_compute.awkward_BitMaskedArray_to_IndexedOptionArray,
            "awkward_BitMaskedArray_to_ByteMaskedArray": cuda_compute.awkward_BitMaskedArray_to_ByteMaskedArray,
            "awkward_NumpyArray_rearrange_shifted": cuda_compute.awkward_NumpyArray_rearrange_shifted,
            "awkward_ByteMaskedArray_reduce_next_64": cuda_compute.awkward_ByteMaskedArray_reduce_next_64,
            "awkward_NumpyArray_reduce_adjust_starts_64": cuda_compute.awkward_NumpyArray_reduce_adjust_starts_64,
            "awkward_RegularArray_reduce_nonlocal_preparenext_64": cuda_compute.awkward_RegularArray_reduce_nonlocal_preparenext_64,
            "awkward_IndexedArray_fill": cuda_compute.awkward_IndexedArray_fill,
            "awkward_IndexedArray_fill_count": cuda_compute.awkward_IndexedArray_fill_count,
            "awkward_IndexedArray_index_of_nulls": cuda_compute.awkward_IndexedArray_index_of_nulls,
            "awkward_IndexedArray_local_preparenext_64": cuda_compute.awkward_IndexedArray_local_preparenext_64,
            "awkward_NumpyArray_prepare_utf8_to_utf32_padded": cuda_compute.awkward_NumpyArray_prepare_utf8_to_utf32_padded,
            "awkward_NumpyArray_utf8_to_utf32_padded": cuda_compute.awkward_NumpyArray_utf8_to_utf32_padded,
            "awkward_UnionArray_flatten_length": cuda_compute.awkward_UnionArray_flatten_length,
            "awkward_UnionArray_flatten_combine": cuda_compute.awkward_UnionArray_flatten_combine,
            "awkward_UnionArray_nestedfill_tags_index": cuda_compute.awkward_UnionArray_nestedfill_tags_index,
            "awkward_UnionArray_fillindex": cuda_compute.awkward_UnionArray_fillindex,
            "awkward_UnionArray_fillindex_count": cuda_compute.awkward_UnionArray_fillindex_count,
            "awkward_UnionArray_fillna": cuda_compute.awkward_UnionArray_fillna,
            "awkward_UnionArray_filltags": cuda_compute.awkward_UnionArray_filltags,
            "awkward_UnionArray_filltags_const": cuda_compute.awkward_UnionArray_filltags_const,
            "awkward_UnionArray_project": cuda_compute.awkward_UnionArray_project,
            "awkward_UnionArray_regular_index": cuda_compute.awkward_UnionArray_regular_index,
            "awkward_UnionArray_regular_index_getsize": cuda_compute.awkward_UnionArray_regular_index_getsize,
            "awkward_UnionArray_simplify": cuda_compute.awkward_UnionArray_simplify,
            "awkward_UnionArray_validity": cuda_compute.awkward_UnionArray_validity,
        }.get(kernel_name)

    def prepare_reducer(self, reducer: ak._reducers.Reducer) -> ak._reducers.Reducer:
        from awkward._connect.cuda import get_cuda_compute_reducer

        return get_cuda_compute_reducer(reducer)
