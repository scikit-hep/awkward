# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np

from awkward._backends.numpy import NumpyBackend
from tests.test_4485_regulararray_compute import assert_error, host_implementation


def test_setup_reused_across_lengths_and_sizes():
    dtype = np.int64
    namespace = host_implementation()
    builds = []
    for name in ("make_unary_transform", "make_reduce_into"):
        factory = namespace[name]

        def tracked(*args, _factory=factory, _name=name, **kwargs):
            builds.append(_name)
            return _factory(*args, **kwargs)

        namespace[name] = tracked
    kernel = NumpyBackend.instance()[
        "awkward_RegularArray_getitem_next_array_regularize", dtype, dtype
    ]
    lengths = [1, 65, *range(2, 40), 64, 1001, 1003, 2000, 1]
    for iteration, length in enumerate(lengths):
        size = iteration % 11 + 1
        source = np.resize(np.array([-size, 0, size - 1], dtype=dtype), length + 3)
        if iteration % 2:
            source[length // 2] = size
        source[length:] = size + 100  # Declared-prefix binding ignores capacity.
        actual = np.full(length + 3, -99, dtype=dtype)
        expected = actual.copy()
        error = kernel(expected, source, length, size)
        result = namespace["regularize"](actual, source, length, size)
        assert_error(result, error)
        np.testing.assert_array_equal(actual, expected)
        setup = namespace["_regularize_setup"](0, 1, actual.dtype.str)
        assert setup.source.array is setup.output.array is setup.status.array is None
        assert len(builds) == (1 if iteration == 0 else 3)
