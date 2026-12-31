# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import pytest

import awkward as ak


class FakeKernel:
    """Stands in for a cupy.ufunc or cupy.ElementwiseKernel."""

    __name__ = "fake"
    nin = 2

    def __call__(self, x, y):
        return (x - y) * (x - y)


def test_override_exists():
    assert hasattr(ak.Array, "__cupy_override_elementwise_kernel__")
    assert hasattr(ak.Record, "__cupy_override_elementwise_kernel__")


def test_override_requires_cuda_backend():
    array = ak.Array([[1.1, -2.2], [], [3.3]])
    with pytest.raises(TypeError, match=r"'cuda' backend, not 'cpu'"):
        array.__cupy_override_elementwise_kernel__(FakeKernel(), array, 1.1)

    record = ak.Record({"x": [1.1, -2.2]})
    with pytest.raises(TypeError, match=r"'cuda' backend, not 'cpu'"):
        record.__cupy_override_elementwise_kernel__(FakeKernel(), record, 1.1)


def test_override_rejects_out():
    array = ak.Array([[1.1, -2.2], [], [3.3]])
    with pytest.raises(TypeError, match="'out' argument is not supported"):
        array.__cupy_override_elementwise_kernel__(
            FakeKernel(), array, 1.1, out=object()
        )


def test_override_rejects_output_arguments():
    array = ak.Array([[1.1, -2.2], [], [3.3]])
    with pytest.raises(TypeError, match="takes 2 input argument"):
        array.__cupy_override_elementwise_kernel__(FakeKernel(), array, 1.1, array)
