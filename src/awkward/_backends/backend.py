# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import ctypes
from abc import ABC, abstractmethod

import awkward as ak
from awkward._kernels import KernelError, KernelKeyType
from awkward._nplikes.array_like import ArrayLike
from awkward._nplikes.numpy import Numpy
from awkward._nplikes.numpy_like import NumpyLike, NumpyMetadata
from awkward._nplikes.shape import ShapeItem
from awkward._singleton import PublicSingleton
from awkward._typing import Callable, NominalMeta, TypeAlias, TypeVar, cast

np = NumpyMetadata.instance()
numpy = Numpy.instance()


T_co = TypeVar("T_co", covariant=True)
KernelType: TypeAlias = "Callable[..., KernelError | None]"


class Backend(PublicSingleton, ABC, metaclass=NominalMeta):
    name: str
    supports_fused_centered_sumofsquares: bool = False

    def __init__(self):
        self._kernels: dict[KernelKeyType, KernelType] = {}

    @property
    @abstractmethod
    def nplike(self) -> NumpyLike:
        raise NotImplementedError

    def __getitem__(self, key: KernelKeyType) -> KernelType:
        # a kernel is immutable, and this lookup is on every operation's hot path
        kernels = self._kernels
        try:
            return kernels[key]
        except KeyError:
            kernel = kernels[key] = self._new_kernel(key)
            return kernel

    @abstractmethod
    def _new_kernel(self, index: KernelKeyType) -> KernelType:
        raise NotImplementedError

    def prepare_reducer(self, reducer: ak._reducers.Reducer) -> ak._reducers.Reducer:
        return reducer

    def validate_carry(
        self, where: ArrayLike, length: ShapeItem, copied: bool
    ) -> tuple[ArrayLike, bool]:
        """Normalize row indices and report an upper-bound failure before gathering.

        Add length once to negative indices, preserving the caller's copy
        permission. Shape-only backends do not inspect index values.
        """
        negative = where < 0
        if not self.nplike.known_data:
            return where, False

        if self.nplike.any(negative):
            if not copied:
                where = self.nplike.asarray(where, copy=True)
            where[negative] += cast(int, length)

        return where, bool(self.nplike.any(where >= length))

    def simplify_index(self, result, index, inner):
        """Compose indices, preserving this backend's validation boundary."""
        self.maybe_kernel_error(
            self[
                "awkward_IndexedArray_simplify",
                result.dtype.type,
                index.dtype.type,
                inner.dtype.type,
            ](result.data, index.data, index.length, inner.data, inner.length)
        )
        return result

    def regularize_list_offsets(self, offsets, content):
        """Validate regular offsets and return the trimmed content and width."""
        start, stop = (
            offsets[0],
            offsets[self.nplike.shape_item_as_index(offsets.length - 1)],
        )
        content = content._getitem_range(start, stop)
        size = ak.index.Index64.empty(1, self.nplike)
        assert size.nplike is self.nplike and offsets.nplike is self.nplike
        self.maybe_kernel_error(
            self[
                "awkward_ListOffsetArray_toRegularArray",
                size.dtype.type,
                offsets.dtype.type,
            ](size.data, offsets.data, offsets.length)
        )
        return content, self.nplike.index_as_shape_item(size[0])

    def drop_none_offsets(self, result, offsets, none_indexes):
        """Rebuild list offsets after dropping missing content."""
        self.maybe_kernel_error(
            self[
                "awkward_ListOffsetArray_drop_none_indexes",
                result.dtype.type,
                none_indexes.dtype.type,
                offsets.dtype.type,
            ](
                result.data,
                none_indexes.data,
                offsets.data,
                offsets.length,
                none_indexes.length,
            )
        )
        return result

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
        """Reduce regular segments; backends may exploit their exact width."""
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

    def prepare_union_offsets(self, offsetsraws):
        """Adapt a live pointer table to the kernel calling convention."""
        return offsetsraws.ctypes.data_as(
            ctypes.POINTER(ctypes.POINTER(ctypes.c_int64))
        )

    def nonzero_list(self, mask_data, offsets, length):
        """Translate each list's boolean mask to local integer indices."""
        nplike = self.nplike
        # bool and int8 have equal width, so the contiguous buffer is viewed.
        mask_data = nplike.ascontiguousarray(mask_data).view(np.int8)
        nextoffsets = ak.index.Index64.empty(offsets.length, nplike)
        carrylength = nplike.index_as_shape_item(nplike.count_nonzero(mask_data))
        nextcarry = ak.index.Index64.empty(carrylength, nplike)
        self.maybe_kernel_error(
            self[
                "awkward_ListOffsetArray_getitem_boolmask",
                nextoffsets.dtype.type,
                nextcarry.dtype.type,
                mask_data.dtype.type,
                offsets.dtype.type,
            ](
                nextoffsets.data,
                nextcarry.data,
                mask_data,
                offsets.data,
                length,
                carrylength,
            )
        )
        return nextoffsets, nextcarry.data

    def format_slice(self, slicer):
        """Format an immediate indexing error according to backend constraints."""
        from awkward._errors import SlicingErrorContext

        return SlicingErrorContext.format_slice(slicer)

    def format_kernel_error(
        self,
        error: KernelError,
    ):
        if error.filename is None:
            filename = ""
        else:
            filename = " (in compiled code: " + error.filename.decode(
                errors="surrogateescape"
            ).lstrip("\n").lstrip("(")

        assert error.str is not None
        message = error.str.decode(errors="surrogateescape")

        if error.attempt != ak._util.kSliceNone:
            message += f" while attempting to get index {error.attempt}"

        message += filename
        return message

    def maybe_kernel_error(self, error: KernelError | None):
        if error is None or error.str is None:
            return
        else:
            raise ValueError(self.format_kernel_error(error))
