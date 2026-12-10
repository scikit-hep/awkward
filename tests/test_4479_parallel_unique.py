# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

from tests.test_4478_cuda_callbacks import load_callbacks
from tests.test_4479_cccl_uniqueness import call


@pytest.mark.parametrize("seed", [0, 7])
@pytest.mark.parametrize("kind", ["offsets", "index", "ranges"])
def test_parallel_unique_matches_cpu(monkeypatch, seed, kind):
    callbacks = load_callbacks(monkeypatch)
    rng = np.random.default_rng(seed)

    for _ in range(100):
        rows = int(rng.choice([0, 1, 2, 5, 37]))
        offsets = np.concatenate(([0], np.cumsum(rng.integers(0, 5, rows)))).astype(
            np.int64
        )
        total = int(offsets[-1])
        if kind == "offsets":
            length = int(rng.integers(1, rows + 6))
            dtype = rng.choice([np.int8, np.int16, np.int32, np.int64])
            arrays = [
                np.full(rows + length + 3, -99, dtype=dtype),
                np.sort(rng.integers(0, 100, length)),
                offsets[:-1].copy(),
            ]
            name = "awkward_unique_offsets"
            scalars = [(1, length), (4, rows)]
        elif kind == "index":
            offsets += int(rng.integers(0, 5))
            arrays = [
                np.full(total + rows + 3, -99, dtype=np.int64),
                np.full(rows + 3, -99, dtype=np.int64),
                offsets,
                rng.integers(0, 2, total + rows + 2, dtype=np.int64),
            ]
            name = "awkward_IndexedArray_unique_next_index_and_offsets_64"
            scalars = [(4, rows)]
        else:
            dtype = rng.choice([np.bool_, np.int8, np.uint64, np.float32, np.float64])
            values = rng.integers(0, 4, total + rows + 3).astype(dtype)
            if values.dtype.kind == "f":
                values[rng.random(values.size) < 0.2] = np.nan
            arrays = [values, offsets, np.full(rows + 3, -99, dtype=np.int64)]
            name = (
                "awkward_unique_ranges_bool"
                if dtype == np.bool_
                else "awkward_unique_ranges"
            )
            scalars = [(2, rows + 1)]
        actual = [array.copy() for array in arrays]
        call(name, arrays, scalars)
        arguments = list(actual)
        for position, value in scalars:
            arguments.insert(position, value)
        getattr(callbacks, name)(*arguments)
        for expected, result in zip(arrays, actual, strict=True):
            np.testing.assert_array_equal(result, expected)
