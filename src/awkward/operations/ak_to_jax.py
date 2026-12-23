# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE


import awkward as ak
from awkward._connect.jax import import_jax
from awkward._dispatch import high_level_function

__all__ = ("to_jax",)


@high_level_function()
def to_jax(array):
    """Converts an Awkward Array into a JAX Array, if possible.

    If the data are numerical and regular (nested lists have equal lengths in
    each dimension, as described by the #ak.Array.type), they can be
    converted to a JAX array and this function returns without an error.

    Otherwise, the function raises an error.

    If `array` is a scalar, it is converted into a JAX scalar.

    This conversion does not require JAX registration or an Awkward JAX backend.
    Awkward data are converted through host NumPy buffers; CUDA-backed inputs
    therefore transfer to host memory. The returned array follows JAX's device
    placement and dtype configuration, including ``jax_enable_x64``. This
    function does not change that configuration.

    See also #ak.from_jax and #ak.to_numpy.

    Args:
        array: Array-like data (anything #ak.to_layout recognizes).

    Returns:
        A JAX array with the same data as `array`, if the conversion is possible.
    """
    # Dispatch
    yield (array,)

    # Implementation
    return _impl(array)


def _impl(array):
    jax = import_jax()
    layout = ak.to_layout(array, allow_record=False, primitive_policy="pass-through")
    if isinstance(layout, ak.contents.Content):
        layout = layout.to_backend("cpu")
        array = layout.to_backend_array(allow_missing=False)
    else:
        array = layout
    return jax.numpy.asarray(array)
