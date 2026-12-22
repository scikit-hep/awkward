# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pytest

import awkward as ak
from awkward._backends.numpy import NumpyBackend


@pytest.mark.parametrize("ascending", [False, True])
@pytest.mark.parametrize("op", [ak.sort, ak.argsort])
def test_sort_listoffsetarray_with_nonzero_offsets_origin(op, ascending):
    content = np.arange(20)[::-1].copy()
    layout = ak.contents.ListOffsetArray(
        ak.index.Index64(np.array([5, 7, 10])), ak.contents.NumpyArray(content)
    )
    expected = op(ak.Array(layout.to_list()), ascending=ascending)
    assert op(layout, ascending=ascending).to_list() == expected.to_list()


CASES = [
    ([2], 1),
    ([2, 2], 2),
    ([2, 5], 2),
    ([2, 4, 4, 6], 4),
    ([6, 6], 2),
    ([2, 5, 999], 2),
]
SPECIALIZATIONS = [("sort", np.int64)] + [
    ("argsort", dtype) for dtype in (np.int32, np.uint32, np.int64, np.uint64)
]


@pytest.fixture(scope="module")
def reference():
    path = Path(__file__).resolve().parents[1] / "awkward-cpp/tests-spec/kernels.py"
    if not path.exists():
        pytest.skip(
            "generated kernel reference is unavailable; run nox -s prepare -- --tests"
        )
    spec = importlib.util.spec_from_file_location("offset_origin_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("op,offset_dtype", SPECIALIZATIONS)
@pytest.mark.parametrize("dtype", [np.int64, np.float64])
@pytest.mark.parametrize("offsets,count", CASES)
@pytest.mark.parametrize("ascending", [False, True])
@pytest.mark.parametrize("stable", [False, True])
def test_nonzero_origin_kernel_contract(
    reference, op, offset_dtype, dtype, offsets, count, ascending, stable
):
    data = np.array([99, 88, 3, 1, 4, 2, 777], dtype=dtype)
    boundaries = np.array(offsets, dtype=offset_dtype)
    output_dtype = dtype if op == "sort" else np.int64
    output = np.full(9, -999, dtype=output_dtype)
    expected = output.tolist()
    if op == "argsort":
        expected[:6] = range(6)
    else:
        expected[: offsets[count - 1]] = data[: offsets[count - 1]].tolist()
    for start, stop in itertools.pairwise(offsets[:count]):
        order = sorted(range(start, stop), key=lambda i: data[i], reverse=not ascending)
        expected[start:stop] = [data[i] if op == "sort" else i - start for i in order]
    oracle = output.tolist()
    getattr(reference, f"awkward_{op}")(
        oracle, data.tolist(), 6, offsets, count, ascending, stable
    )
    assert oracle == expected
    key = (f"awkward_{op}", output_dtype, dtype, offset_dtype)
    error = NumpyBackend.instance()[key](
        output, data, 6, boundaries, count, ascending, stable
    )
    assert error.str is None
    np.testing.assert_array_equal(output, expected)
    np.testing.assert_array_equal(data, [99, 88, 3, 1, 4, 2, 777])


@pytest.mark.parametrize("dtype", [np.int32, np.uint32, np.int64])
@pytest.mark.parametrize("ascending", [False, True])
def test_valid_listoffset_view_and_public_sorting(dtype, ascending):
    content = np.arange(20)[::-1].copy()
    offsets = np.array([5, 7, 10], dtype=dtype)
    layout = ak.contents.ListOffsetArray(
        ak.index.Index(offsets), ak.contents.NumpyArray(content)
    )
    assert ak.validity_error(layout) == ""
    assert layout.to_list() == [content[5:7].tolist(), content[7:10].tolist()]
    for op in (ak.sort, ak.argsort):
        actual = op(layout, ascending=ascending)
        expected = op(ak.Array(layout.to_list()), ascending=ascending)
        assert actual.to_list() == expected.to_list()
    np.testing.assert_array_equal(offsets, [5, 7, 10])
    np.testing.assert_array_equal(content, np.arange(20)[::-1])


@pytest.mark.parametrize("duplicate", [False, True])
@pytest.mark.parametrize("optional", [False, True])
def test_uniqueness_with_unused_prefix_and_tail(duplicate, optional):
    values = [99, 99, 1, 2, 3, 4, 4 if duplicate else 5, 88, 88]
    content = ak.contents.NumpyArray(np.array(values))
    if optional:
        content = ak.contents.IndexedOptionArray(
            ak.index.Index64(np.array([0, -1, 2, 3, 4, 5, 6, -1, 8])), content
        )
    layout = ak.contents.ListOffsetArray(
        ak.index.Index64(np.array([2, 5, 5, 7])), content
    )
    assert ak.is_valid(layout)
    assert ak._do.is_unique(layout, axis=-1) is not duplicate
    compact = ak.to_layout(layout.to_list())
    assert (
        ak._do.unique(layout, axis=-1).to_list()
        == ak._do.unique(compact, axis=-1).to_list()
    )
