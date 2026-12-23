# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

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
