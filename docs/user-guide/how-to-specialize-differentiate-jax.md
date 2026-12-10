# Interoperating with JAX

Awkward's JAX backend and pytree/autodiff integration have been removed after
[the deprecation discussion](https://github.com/scikit-hep/awkward/discussions/3603).
`backend="jax"`, `ak.to_backend(..., "jax")`, and `ak.jax.register_and_check()`
are no longer supported. The conversion functions {func}`ak.to_jax` and
{func}`ak.from_jax` remain available without registration.

## Convert dense data for JAX computation

Convert regular numerical data before entering JAX transformations:

```python
import awkward as ak
import jax
import jax.numpy as jnp

array = ak.Array([[1.0, 2.0], [3.0, 4.0]])
dense = ak.to_jax(array)
result = jax.jit(lambda x: jnp.sum(x * x, axis=1))(dense)
back = ak.from_jax(result)
assert back.to_list() == [5.0, 25.0]
assert ak.backend(back) == "cpu"
```

`ak.to_jax` accepts dense, regular numerical data. Ragged lists, records and
missing values cannot be represented directly as a dense JAX array and raise
an error. Conversions go through host NumPy arrays; CUDA-backed Awkward inputs
are transferred to host memory. JAX then handles output device placement.

`ak.from_jax` creates ordinary CPU-backed Awkward arrays. Data on an accelerator
are transferred to the host. CPU data may share a read-only NumPy view; a
zero-copy conversion is not guaranteed. Its `regulararray`, `highlevel`,
`behavior`, `attrs` and `primitive_policy` options remain available. Imported
arrays must have a dtype supported by ordinary Awkward numerical layouts;
JAX-specific dtypes such as `bfloat16` are not retained as JAX-backed buffers.

## Configuration and transformation boundaries

Conversions leave JAX's configuration unchanged. In particular, JAX's
`jax_enable_x64` setting controls whether a JAX result can retain 64-bit
numerical dtypes. Enable it explicitly if your application needs them:

```python
jax.config.update("jax_enable_x64", True)
```

JAX transformations operate on the converted dense JAX arrays, rather than
Awkward layouts. Convert a result back only after `jit`, `grad`, `jvp` or `vjp`
has produced a concrete array. Calling `ak.from_jax` on a tracer raises an
error; Awkward no longer registers layouts as JAX pytrees or provides JAX
reducers, differentiation rules or a JAX-backed high-level Array.
