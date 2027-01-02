# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import gc
import pickle
import weakref

import pytest

import awkward as ak
from awkward._connect import cpu
from awkward._connect.lazy._executor import IRExecutor
from awkward._connect.lazy._lazy_impl import LazyAwkwardArray


@pytest.mark.parametrize("fuse", [False, True])
@pytest.mark.parametrize("max_bytes", [None, 1])
def test_invalidate_input_refreshes_cached_roots(fuse, max_bytes):
    base = ak.Array([[1, 2], [], [3]])
    source = LazyAwkwardArray.from_array(base, IRExecutor(max_bytes=max_bytes))
    mapped = source + 1
    total = mapped.sum()
    first = mapped.compute(fuse=fuse)
    assert mapped.compute(fuse=fuse) is first
    assert ak.to_list(total.compute(fuse=fuse)) == [5, 0, 4]

    base.layout.content.data[0] = 10
    source.invalidate()
    refreshed = mapped.compute(fuse=fuse)
    assert ak.to_list(refreshed) == [[11, 3], [], [4]]
    assert mapped.compute(fuse=fuse) is refreshed
    assert ak.to_list(total.compute(fuse=fuse)) == [14, 0, 4]


@pytest.mark.parametrize("fuse", [False, True])
def test_invalidate_other_input_across_executors(fuse):
    left = cpu.lazy(ak.Array([[1, 2], []]))
    base = ak.Array([[3, 4], []])
    right = cpu.lazy(base)
    expr = left + (right * 2)
    assert ak.to_list(expr.compute(fuse=fuse)) == [[7, 10], []]

    base.layout.content.data[0] = 5
    right.invalidate()
    assert ak.to_list(expr.compute(fuse=fuse)) == [[11, 10], []]


@pytest.mark.parametrize("fuse", [False, True])
def test_invalidate_separate_wrappers_of_same_array(fuse):
    base = ak.Array([[1, 2], [], [3]])
    source = cpu.lazy(base)
    expr = cpu.lazy(base) + 1
    independent = cpu.lazy(ak.Array([[1, 2], [], [3]])) + 1
    cached = independent.compute(fuse=fuse)
    assert ak.to_list(expr.compute(fuse=fuse)) == [[2, 3], [], [4]]

    base.layout.content.data[0] = 10
    source.invalidate()
    assert ak.to_list(expr.compute(fuse=fuse)) == [[11, 3], [], [4]]
    assert independent.compute(fuse=fuse) is cached


@pytest.mark.parametrize("fuse", [False, True])
def test_lazy_input_preserves_record_field_access(fuse):
    base = ak.zip({"_lazy_readers": [[1, 2], [3]], "x": [[4, 5], [6]]})
    assert ak.to_list(base._lazy_readers) == [[1, 2], [3]]

    source = cpu.lazy(base)
    source.compute(fuse=fuse)
    assert ak.to_list(base._lazy_readers) == ak.to_list(base["_lazy_readers"])
    source.invalidate()
    assert ak.to_list(base._lazy_readers) == ak.to_list(base["_lazy_readers"])


def test_reader_registry_releases_array():
    from awkward._connect.lazy._ir import _array_readers

    base = ak.Array([1, 2])
    key = id(base)
    base_ref = weakref.ref(base)
    source = cpu.lazy(base)
    source.compute()
    assert key in _array_readers

    del source, base
    gc.collect()
    assert base_ref() is None
    assert key not in _array_readers


def test_pickle_does_not_keep_stale_input_caches():
    left = cpu.lazy(ak.Array([[1, 2]]))
    right = cpu.lazy(ak.Array([[3, 4]]))
    expr = left + right
    expr.compute()

    right, expr = pickle.loads(pickle.dumps((right, expr)))
    right.compute().layout.content.data[0] = 10
    right.invalidate()
    assert ak.to_list(expr.compute()) == [[11, 6]]


@pytest.mark.parametrize("reduce", [False, True])
def test_fused_metadata_matches_eager(reduce):
    left = ak.Array(
        [[1, 2], [], [3]], attrs={"source": "left"}, named_axis={"event": 0}
    )
    right = ak.Array(
        [[4, 5], [], [6]],
        attrs={"source": "right", "unit": "GeV"},
        named_axis={"track": 1},
    )
    expr = (cpu.lazy(left) + cpu.lazy(right)) * 2
    expected = (left + right) * 2
    if reduce:
        expr = expr.sum()
        expected = ak.sum(expected, axis=-1)

    for fuse in (False, True):
        actual = expr.compute(fuse=fuse)
        assert ak.to_list(actual) == ak.to_list(expected)
        assert actual.named_axis == expected.named_axis
        assert actual.attrs == expected.attrs
    assert expr.executor.fused_hits["cpu"] == 1
    assert left.named_axis == {"event": 0}
    assert right.named_axis == {"track": 1}


def test_fusion_rejects_conflicting_axis_names():
    left = ak.Array([[1, 2]], named_axis={"event": 0})
    right = ak.Array([[3, 4]], named_axis={"other": 0})
    with pytest.raises(ValueError, match="named axes are incompatible"):
        (cpu.lazy(left) + cpu.lazy(right)).compute()
