# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest

import awkward as ak

ragged = ak.Array([[1.0, 2.0, 3.0], [], [4.0, 5.0], [0.5]])
flat = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 0.5])
ragged_weights = ak.Array([[1.0, 2.0, 1.0], [], [3.0, 1.0], [2.0]])
flat_weights = np.array([1.0, 2.0, 1.0, 3.0, 1.0, 2.0])


def assert_all_numpy(result):
    for item in result if isinstance(result, (tuple, list)) else (result,):
        if isinstance(item, list):
            assert_all_numpy(item)
        else:
            assert type(item) is np.ndarray


def assert_same(result, expected):
    assert_all_numpy(result)
    if isinstance(expected, (tuple, list)):
        assert len(result) == len(expected)
        for r, e in zip(result, expected, strict=True):
            assert_same(r, e)
    else:
        np.testing.assert_array_equal(result, expected)


def test_histogram():
    assert_same(np.histogram(ak.flatten(ragged)), np.histogram(flat))
    assert_same(
        np.histogram(ragged, bins=4, range=(0, 6), weights=ragged_weights),
        np.histogram(flat, bins=4, range=(0, 6), weights=flat_weights),
    )
    assert_same(
        np.histogram(ragged, bins=ak.Array([0.0, 2.0, 6.0]), density=True),
        np.histogram(flat, bins=np.array([0.0, 2.0, 6.0]), density=True),
    )
    assert_same(np.histogram(ragged, bins="auto"), np.histogram(flat, bins="auto"))


def test_histogram_bin_edges():
    assert_same(np.histogram_bin_edges(ragged), np.histogram_bin_edges(flat))
    assert_same(
        np.histogram_bin_edges(ragged, bins=3, range=(0, 6)),
        np.histogram_bin_edges(flat, bins=3, range=(0, 6)),
    )


def test_histogram2d():
    assert_same(
        np.histogram2d(ak.flatten(ragged), ak.flatten(ragged)),
        np.histogram2d(flat, flat),
    )
    assert_same(
        np.histogram2d(ragged, 2 * ragged, bins=[3, 4], weights=ragged_weights),
        np.histogram2d(flat, 2 * flat, bins=[3, 4], weights=flat_weights),
    )
    # mixing Awkward and NumPy arguments
    assert_same(
        np.histogram2d(ak.flatten(ragged), 2 * flat, bins=ak.Array([0.0, 1.0, 6.0])),
        np.histogram2d(flat, 2 * flat, bins=np.array([0.0, 1.0, 6.0])),
    )


def test_histogramdd():
    assert_same(
        np.histogramdd((ragged, 2 * ragged, ragged), bins=2, weights=ragged_weights),
        np.histogramdd((flat, 2 * flat, flat), bins=2, weights=flat_weights),
    )
    # an (N, D) NumPy sample is kept as it is, not flattened
    sample = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 0.5]])
    assert_same(
        np.histogramdd(sample, bins=3, weights=ak.Array([1.0, 2.0, 3.0])),
        np.histogramdd(sample, bins=3, weights=np.array([1.0, 2.0, 3.0])),
    )


def test_option_type_without_missing_values():
    masked = ak.Array([[1.0, None, 2.0], [3.0]])[:, [0, -1]]
    assert_same(
        np.histogram(masked, bins=2),
        np.histogram(np.array([1.0, 2.0, 3.0, 3.0]), bins=2),
    )


@pytest.mark.parametrize(
    "data",
    [
        ak.Array([[1.0, None], [2.0]]),
        ak.Array([[1.0, 2.0], None]),
        ak.Array([[[1.0], None], [[2.0]]]),
        ak.Array([1.0, None, 2.0]),
    ],
)
def test_missing_values(data):
    with pytest.raises(ValueError, match="missing values"):
        np.histogram(data)
    # also as weights, against data with the same structure
    with pytest.raises(ValueError, match="missing values"):
        np.histogram(ak.ones_like(data), weights=data)


def test_missing_lists_at_different_positions():
    data = ak.Array([[1.0, 2.0], None])
    weights = ak.Array([None, [3.0, 4.0]])
    with pytest.raises(ValueError, match="missing values"):
        np.histogram(data, bins=2, weights=weights)
    with pytest.raises(ValueError, match="missing values"):
        np.histogram2d(data, weights, bins=2)


def test_unions_of_lists_and_numbers():
    with pytest.raises(TypeError, match="mixes lists and numbers"):
        np.histogram(
            ak.Array([[1.0, 2.0], 3.0]), bins=2, weights=ak.Array([1.0, [2.0, 3.0]])
        )


def test_matplotlib_hist2d():
    pytest.importorskip("matplotlib")
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    try:
        counts, xedges, yedges, _ = ax.hist2d(ak.flatten(ragged), ak.flatten(ragged))
        expected = np.histogram2d(flat, flat)
        np.testing.assert_array_equal(counts, expected[0])
        np.testing.assert_array_equal(xedges, expected[1])
        np.testing.assert_array_equal(yedges, expected[2])

        # ragged arrays are flattened, as NumPy does for multidimensional data
        counts, _, _, _ = ax.hist2d(ragged, 2 * ragged, bins=3)
        np.testing.assert_array_equal(counts, np.histogram2d(flat, 2 * flat, bins=3)[0])
    finally:
        plt.close(fig)


def test_records_are_rejected():
    records = ak.Array([{"x": 1.0, "y": 10.0}, {"x": 2.0, "y": 20.0}])
    with pytest.raises(TypeError, match="records"):
        np.histogram(records, bins=2)
    with pytest.raises(TypeError, match="records"):
        np.histogram(ak.Array([[{"x": 1.0}], []]), bins=2)
    with pytest.raises(TypeError, match="records"):
        np.histogram2d(ak.Array([1.0, 2.0]), records, bins=2)
    with pytest.raises(TypeError, match="records"):
        np.histogram(ak.Array([{"x": 1.0}, 2.0]), bins=2)
    # a field of the records is fine
    assert_same(
        np.histogram(records.x, bins=2), np.histogram(np.array([1.0, 2.0]), bins=2)
    )


@pytest.mark.parametrize(
    ("data", "weights"),
    [
        # same number of values, different shapes
        (
            ak.to_regular(ak.Array([[1.0, 2.0], [3.0, 4.0]])),
            ak.Array([1.0, 2.0, 3.0, 4.0]),
        ),
        # same number of values, different list lengths
        (ak.Array([[1.0, 2.0], [3.0]]), ak.Array([[1.0], [2.0, 3.0]])),
        # different list lengths at a deeper axis
        (
            ak.Array([[[1.0, 2.0], [3.0]], [[4.0]]]),
            ak.Array([[[1.0], [2.0, 3.0]], [[4.0]]]),
        ),
        # NumPy weights against ragged data
        (ak.Array([[1.0, 2.0], [3.0]]), np.array([1.0, 2.0, 3.0])),
    ],
)
def test_structures_must_match(data, weights):
    with pytest.raises(ValueError, match="same structure"):
        np.histogram(data, bins=2, weights=weights)
    with pytest.raises(ValueError, match="same structure"):
        np.histogram2d(data, weights, bins=2)
    with pytest.raises(ValueError, match="same structure"):
        np.histogramdd((data, data), bins=2, weights=weights)


def test_matching_structures():
    data = ak.Array([[[1.0, 2.0], [3.0]], [], [[4.0]]])
    weights = ak.Array([[[1.0, 2.0], [3.0]], [], [[4.0]]])
    assert_same(
        np.histogram(data, bins=2, weights=weights),
        np.histogram(
            np.array([1.0, 2.0, 3.0, 4.0]),
            bins=2,
            weights=np.array([1.0, 2.0, 3.0, 4.0]),
        ),
    )
    # regular Awkward data with NumPy weights of the same shape
    regular = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert_same(
        np.histogram(ak.Array(regular), bins=2, weights=regular),
        np.histogram(regular, bins=2, weights=regular),
    )


def test_only_bins_are_awkward():
    # the data are NumPy arrays, so NumPy flattens them; only the bins and
    # the result types come from the Awkward overload
    assert_same(
        np.histogram(flat, bins=ak.Array([0.0, 2.0, 6.0]), weights=flat_weights),
        np.histogram(flat, bins=np.array([0.0, 2.0, 6.0]), weights=flat_weights),
    )
    assert_same(
        np.histogram2d(flat, 2 * flat, bins=ak.Array([0.0, 3.0, 12.0])),
        np.histogram2d(flat, 2 * flat, bins=np.array([0.0, 3.0, 12.0])),
    )


def test_typetracer():
    with pytest.raises(TypeError, match="typetracer"):
        np.histogram(ak.Array([1.0, 2.0, 3.0], backend="typetracer"), bins=2)
