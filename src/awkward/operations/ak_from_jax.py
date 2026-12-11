# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE


from awkward._connect.jax import import_jax
from awkward._dispatch import high_level_function
from awkward._layout import from_arraylib, wrap_layout
from awkward._nplikes.numpy import Numpy

__all__ = ("from_jax",)


@high_level_function()
def from_jax(
    array,
    *,
    regulararray=False,
    highlevel=True,
    behavior=None,
    attrs=None,
    primitive_policy="error",
):
    """Converts a JAX Array into an Awkward Array.

    The result uses Awkward's CPU backend. Device-resident data are transferred
    to the host; CPU data may share a read-only NumPy view of the JAX buffer.
    No JAX backend registration is needed. This conversion requires a concrete
    array and cannot be differentiated or traced through with JAX.
    JAX configuration is left unchanged. Only dtypes supported by ordinary
    Awkward numerical layouts can be imported; JAX-specific dtypes such as
    ``bfloat16`` cannot be retained as JAX-backed buffers.

    The resulting layout may involve the following #ak.contents.Content types
    (only):

    * #ak.contents.NumpyArray
    * #ak.contents.RegularArray if `regulararray=True`.

    See also #ak.to_jax, #ak.from_numpy and #ak.from_jax.

    Args:
        array (jax.Array): The JAX Array to convert into an Awkward Array.
        regulararray (bool): If True and the array is multidimensional,
            the dimensions are represented by nested #ak.contents.RegularArray
            nodes; if False and the array is multidimensional, the dimensions
            are represented by a multivalued #ak.contents.NumpyArray.shape.
            If the array is one-dimensional, this has no effect.
        highlevel (bool): If True, return an #ak.Array; otherwise, return
            a low-level #ak.contents.Content subclass.
        behavior (None or dict): Custom #ak.behavior for the output array, if
            high-level.
        attrs (None or dict): Custom attributes for the output array, if
            high-level.

    Returns:
        An #ak.Array built from the given JAX array.
    """
    jax = import_jax()
    if isinstance(array, jax.core.Tracer):
        raise TypeError(
            "ak.from_jax requires a concrete JAX array; JAX tracers cannot be "
            "converted to CPU-backed Awkward arrays"
        )
    if not isinstance(array, jax.Array):
        raise TypeError(f"ak.from_jax requires a JAX array, not {type(array).__name__}")
    array = Numpy.instance().asarray(jax.device_get(array))
    return wrap_layout(
        from_arraylib(array, regulararray, False, primitive_policy=primitive_policy),
        highlevel=highlevel,
        behavior=behavior,
        attrs=attrs,
    )
