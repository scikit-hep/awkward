# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""Optional dense-array conversions; no JAX backend or pytree registration."""

import sys


def import_jax():
    try:
        import jax
    except ModuleNotFoundError as err:
        if err.name != "jax":
            raise
        raise ModuleNotFoundError(
            "install the 'jax' package to use ak.to_jax or ak.from_jax:\n\n"
            "    python -m pip install jax\n"
        ) from err
    return jax


def is_jax_array(array):
    # Real JAX arrays require JAX to be loaded already. Do not import the
    # optional dependency while inspecting unrelated CPU objects.
    jax = sys.modules.get("jax")
    if jax is None:
        return False
    # JAX may still be initializing when Awkward inspects an error argument.
    array_type = getattr(jax, "Array", None)
    if array_type is not None and isinstance(array, array_type):
        return True
    tracer_type = getattr(getattr(jax, "core", None), "Tracer", None)
    return tracer_type is not None and isinstance(array, tracer_type)
