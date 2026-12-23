# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""Host execution of the cuda.compute operators behind nonlocal nextshifts.

Host substitutes do not test GPU compilation or execution; tests-cuda runs the
same cases through real CUDA dispatch.
"""

import ast
import copy
from functools import lru_cache
from pathlib import Path
from threading import RLock
from types import SimpleNamespace

import numpy as np
import pytest

import awkward as ak
from awkward._backends.numpy import NumpyBackend

KERNEL = "awkward_ListOffsetArray_reduce_nonlocal_nextshifts_64"
KEY = (KERNEL,) + (np.int64,) * 7
CUDA = Path(ak.__file__).parent / "_connect/cuda"


def arguments(counts, outer_offsets, *, prefix=0, extra=0, carry=None):
    """Kernel arguments; every output has sentinels and ``extra`` spare entries."""
    offsets = np.concatenate(([prefix], prefix + np.cumsum(counts))).astype(np.int64)
    outer = np.asarray(outer_offsets, dtype=np.int64)
    maxcount = int(max(counts, default=0))
    if carry is None:
        carry = np.arange(prefix, offsets[-1])
    carry = np.asarray(carry, dtype=np.int64)
    return [
        np.full(maxcount + extra, -123, dtype=np.int64),
        np.full(offsets[-1] + extra, -123, dtype=np.int64),
        np.full(len(carry) + extra, -123, dtype=np.int64),
        offsets,
        len(counts),
        outer[:-1].copy(),
        outer,
        len(outer) - 1,
        maxcount,
        len(carry),
        carry,
    ]


def random_arguments(seed):
    rng = np.random.default_rng(seed)
    rows = int(rng.integers(0, 30))
    counts = rng.integers(0, 7, rows)
    groups = int(rng.integers(1, 6))
    outer = np.sort(rng.integers(0, rows + 1, groups - 1))
    prefix = int(rng.integers(0, 4))
    total = int(counts.sum())
    # Reordered and repeated gathers must read the completed missing buffer.
    carry = prefix + rng.integers(0, total, total + 3) if total else []
    return arguments(
        counts, [0, *outer, rows], prefix=prefix, extra=int(seed % 3), carry=carry
    )


CASES = {
    "no-groups": lambda: arguments([], [0]),
    "empty-group": lambda: arguments([], [0, 0]),
    "empty-rows": lambda: arguments([0, 0, 0], [0, 2, 3]),
    "one-group": lambda: arguments([2, 0, 3, 1], [0, 4]),
    "empty-last-group": lambda: arguments([2, 0, 3, 1], [0, 1, 4, 4]),
    "nonzero-origin": lambda: arguments([2, 0, 3, 1], [0, 1, 4], prefix=5),
    "long-columns": lambda: arguments([1, 0, 1025, 3], [0, 3, 4]),
    "long-group": lambda: arguments([i % 4 for i in range(3000)], [0, 2500, 3000]),
    "spare-capacity": lambda: arguments([2, 0, 3, 1], [0, 2, 4], extra=4),
    **{f"random-{i}": lambda i=i: random_arguments(i) for i in range(40)},
}


def host_kernel(builds):
    """The dispatched kernel, with CCCL launches replaced by Python loops."""
    arrays = {}

    class Buffer(np.ndarray):
        @property
        def __cuda_array_interface__(self):
            arrays[self.ctypes.data] = self
            return {
                "shape": self.shape,
                "strides": None,
                "typestr": self.dtype.str,
                "data": (self.ctypes.data, False),
                "version": 3,
            }

    class Discard:
        pass

    def make_unary_transform(**kwargs):
        builds.append(kwargs["op"])

        def launch(*, d_in, d_out, op, num_items, stream):
            assert stream == "current stream"
            for i in range(num_items):
                value = op(np.int64(i))
                if not isinstance(d_out, Discard):
                    d_out[i] = value

        return launch

    def load(filename, names, namespace):
        # The real path and module name let coverage see the operator bodies.
        path = CUDA / filename
        tree = ast.parse(path.read_text())
        body = [
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef))
            and (names is None or node.name in names)
        ]
        exec(
            compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"),
            namespace,
        )
        return namespace

    prepared = load(
        "_prepared_gather.py",
        None,
        {
            "__name__": "awkward._connect.cuda._prepared_gather",
            "np": np,
            "cp": SimpleNamespace(
                cuda=SimpleNamespace(
                    runtime=SimpleNamespace(getDevice=lambda: 0),
                    driver=SimpleNamespace(ctxGetCurrent=lambda: 1),
                )
            ),
            "CountingIterator": lambda start: start,
            "DiscardIterator": Discard,
            "make_op_adapter": lambda op: op,
            "make_unary_transform": make_unary_transform,
            "lru_cache": lru_cache,
            "_lock": RLock(),
        },
    )
    # CCCL substitutes device arrays for these proxies in compiled operators.
    state = prepared["_ArrayState"]

    def item(self, i):
        assert 0 <= i < len(self)
        return arrays[self.data_ptr()][i]

    def set_item(self, i, value):
        assert 0 <= i < len(self)
        arrays[self.data_ptr()][i] = value

    state.__getitem__ = item
    state.__setitem__ = set_item

    def kernel(*args):
        (nummissing, missing, nextshifts, offsets) = args[:4]
        outer, outlength, maxcount, nextlen, carry = args[6:]
        buffers = [
            x.view(Buffer)
            for x in (nummissing, missing, nextshifts, offsets, outer, carry)
        ]
        nummissing, missing, nextshifts, offsets, outer, carry = buffers
        prepared["nonlocal_missing"](
            nummissing, missing, offsets, outer, outlength, maxcount, "current stream"
        )
        prepared["gather_offsets"](
            nextshifts, carry, missing, nextlen, "current stream"
        )

    kernel.setup = lambda: prepared["_missing_setup"](0, 1, *("<i8",) * 4)
    return kernel


@pytest.mark.parametrize("case", CASES)
def test_operators_match_cpu(case):
    actual = CASES[case]()
    expected = copy.deepcopy(actual)
    assert not NumpyBackend.instance()[KEY](*expected).str
    host_kernel([])(*actual)
    for x, y in zip(actual[:3], expected[:3], strict=True):
        np.testing.assert_array_equal(x, y)


def test_setup_is_reused_across_sizes_without_retaining_buffers():
    builds = []
    kernel = host_kernel(builds)
    for case in ("one-group", "nonzero-origin", "long-columns", "spare-capacity"):
        kernel(*CASES[case]())
    # One build for the missing counts and one for the gather, for all sizes.
    assert len(builds) == 2
    setup = kernel.setup()
    for state in (setup.nummissing, setup.missing, setup.offsets, setup.outer):
        assert state.data_ptr() == len(state) == 0
