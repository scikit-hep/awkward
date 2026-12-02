# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""Optional dense-array conversions; no JAX backend or pytree registration."""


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
    # Keep ordinary Awkward imports independent of the optional JAX package.
    return type(array).__module__.partition(".")[0] in ("jax", "jaxlib")
