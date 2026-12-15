# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import pytest

import awkward as ak

cp = pytest.importorskip("cupy")
pytest.importorskip("cuda.compute")
_compute = pytest.importorskip("awkward._connect.cuda._compute")


@pytest.mark.parametrize("name", ["sum", "prod", "min", "max", "count_nonzero"])
@pytest.mark.parametrize("regular", [False, True])
def test_public_reduction_preserves_dispatch_hint(monkeypatch, name, regular):
    data = cp.asarray([1, 2, 3, 4, 5, 6], dtype=cp.int64)
    if regular:
        layout = ak.contents.RegularArray(ak.contents.NumpyArray(data), 2)
        expected_hint = 2
    else:
        layout = ak.contents.ListOffsetArray(
            ak.index.Index64(cp.asarray([0, 2, 2, 6], dtype=cp.int64)),
            ak.contents.NumpyArray(data),
        )
        expected_hint = None if name == "count_nonzero" else 6
    array = ak.Array(layout)
    reduce = getattr(ak, name)
    expected = reduce(ak.to_backend(array, "cpu"), axis=-1).to_list()
    reduce(array, axis=-1)
    cp.cuda.get_current_stream().synchronize()
    raw_reduce = _compute._segmented_reduce_raw
    hints = []

    def checked_reduce(**kwargs):
        hints.append(kwargs["max_segment_size"])
        return raw_reduce(**kwargs)

    monkeypatch.setattr(_compute, "_segmented_reduce_raw", checked_reduce)
    for _ in range(5):
        result = reduce(array, axis=-1)
    assert hints == [expected_hint] * 5
    assert ak.to_list(result) == expected


def test_mutated_small_ragged_offsets_keep_safe_bound(monkeypatch):
    data = cp.asarray([1, 2, 3, 4, 5, 6], dtype=cp.int64)
    offsets = cp.asarray([0, 2, 2, 6], dtype=cp.int64)
    array = ak.Array(
        ak.contents.ListOffsetArray(
            ak.index.Index64(offsets), ak.contents.NumpyArray(data)
        )
    )
    raw_reduce = _compute._segmented_reduce_raw
    hints = []

    def checked_reduce(**kwargs):
        hints.append(kwargs["max_segment_size"])
        return raw_reduce(**kwargs)

    monkeypatch.setattr(_compute, "_segmented_reduce_raw", checked_reduce)
    assert ak.to_list(ak.sum(array, axis=-1)) == [3, 0, 18]
    offsets[1:3] = cp.asarray([1, 1], dtype=cp.int64)
    assert ak.to_list(ak.sum(array, axis=-1)) == [1, 0, 20]
    assert hints == [6, 6]
