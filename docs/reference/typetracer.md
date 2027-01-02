---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.14.1
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

# Type tracing with `ak.typetracer`

:::{note}
This page is for advanced users who need to inspect array structure or track
buffer access. For everyday array operations, start with the
{doc}`user guide </user-guide/index>`.
:::

Type tracing lets Awkward Array determine the structure and data types of an
operation's output without reading the underlying values. The
`ak.typetracer` module exposes helpers for advanced workflows such as planning
which buffers a computation needs.

## Create a typetracer from a form

A form describes an array's layout and data types. Use
{func}`ak.typetracer.typetracer_from_form` to create a typetracer-backed array from a
form. The result retains the layout structure, with unknown values.

```{code-cell} ipython3
import awkward as ak

array = ak.Array([[1, 2], [], [3]])
traced = ak.typetracer.typetracer_from_form(array.layout.form)

assert ak.backend(traced) == "typetracer"
assert traced.layout.form == array.layout.form
```

## Track buffer access

Use {func}`ak.typetracer.typetracer_with_report` with a form whose nodes have
form keys to create a typetracer and a {class}`ak.typetracer.TypeTracerReport`.
The report distinguishes buffers whose shapes are needed
({attr}`~ak.typetracer.TypeTracerReport.shape_touched`) from buffers whose data
are needed ({attr}`~ak.typetracer.TypeTracerReport.data_touched`).

## API reference

```{tableofcontents}
```

```{py:data} ak.typetracer.unknown_length

Sentinel for an array dimension whose length cannot be determined without data.
```
