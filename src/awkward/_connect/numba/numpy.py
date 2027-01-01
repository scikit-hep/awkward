# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""NumPy overloads for flat numeric Awkward views inside Numba."""

import numba
import numpy

from awkward._connect.numba.arrayview import ArrayViewType, array_supported
from awkward._connect.numba.layout import NumpyArrayType


def _is_flat_numeric(value):
    return (
        isinstance(value, ArrayViewType)
        and isinstance(value.type, NumpyArrayType)
        and value.type.ndim == 1
        and array_supported(value.type.inner_dtype)
    )


def _register_unary(function):
    @numba.extending.overload(function)
    def overload(a):
        if _is_flat_numeric(a):

            def impl(a):
                return function(numpy.asarray(a))

            return impl


def _register_axis_dtype(function):
    @numba.extending.overload(function)
    def overload(a, axis=None, dtype=None):
        if _is_flat_numeric(a):

            def impl(a, axis=None, dtype=None):
                return function(numpy.asarray(a), axis=axis, dtype=dtype)

            return impl


def _register_dot():
    @numba.extending.overload(numpy.dot)
    def overload_dot_2(a, b):
        a_flat = _is_flat_numeric(a)
        b_flat = _is_flat_numeric(b)
        if a_flat and b_flat:

            def impl_both(a, b):
                return numpy.dot(numpy.asarray(a), numpy.asarray(b))

            return impl_both
        if a_flat and isinstance(b, numba.types.Array):

            def impl_left(a, b):
                return numpy.dot(numpy.asarray(a), b)

            return impl_left
        if isinstance(a, numba.types.Array) and b_flat:

            def impl_right(a, b):
                return numpy.dot(a, numpy.asarray(b))

            return impl_right

    @numba.extending.overload(numpy.dot)
    def overload_dot_3(a, b, out):
        if not isinstance(out, numba.types.Array):
            return None
        if _is_flat_numeric(a) and isinstance(b, numba.types.Array):

            def impl_left(a, b, out):
                return numpy.dot(numpy.asarray(a), b, out)

            return impl_left
        if isinstance(a, numba.types.Array) and _is_flat_numeric(b):

            def impl_right(a, b, out):
                return numpy.dot(a, numpy.asarray(b), out)

            return impl_right


_register_axis_dtype(numpy.sum)
_register_dot()

for _function in (
    numpy.prod,
    numpy.min,
    numpy.max,
    numpy.mean,
    numpy.std,
    numpy.var,
    numpy.median,
    numpy.argmin,
    numpy.argmax,
    numpy.all,
    numpy.any,
    numpy.cumsum,
    numpy.cumprod,
    numpy.sort,
    numpy.argsort,
):
    _register_unary(_function)
