# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import gc
import weakref

import numpy as np
import pytest

import awkward as ak

cp = pytest.importorskip("cupy")
pytest.importorskip("cuda.compute")


@pytest.mark.parametrize("count", [0, 3, 65, 4097])
@pytest.mark.parametrize("copied", [False, True])
@pytest.mark.parametrize("invalid", [False, True])
def test_validation_matches_existing_mask_semantics(count, copied, invalid):
    from awkward._connect.cuda._regular_carry_validation import validate_carry

    values = np.arange(count, dtype=np.int64) % 4
    values[::3] = -1
    if invalid and count:
        values[-1] = 4
    expected_input = values.copy()
    expected = expected_input if copied else expected_input.copy()
    expected[expected < 0] += 4
    with cp.cuda.Stream(non_blocking=True):
        source = cp.asarray(values)
        result, bad = validate_carry(source, 4, copied)
        assert bad == (invalid and count > 0)
        np.testing.assert_array_equal(result.get(), expected)
        np.testing.assert_array_equal(source.get(), expected if copied else values)


def test_parameter_and_shape_reuse_on_two_streams(monkeypatch):
    from awkward._connect.cuda import _regular_carry_validation as validation

    validation._setup.cache_clear()
    streams = (cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True))
    sources = []
    for stream in streams:
        with stream:
            arrays = [cp.full(count, -1, dtype=cp.int64) for count in (3, 65, 4097)]
            for source in arrays:
                result, bad = validation.validate_carry(source, 4, False)
                assert not bad
                np.testing.assert_array_equal(result.get(), 3)
            sources.append(arrays)

    def forbidden(*args, **kwargs):
        raise AssertionError("warmed validation must not rebuild or upload parameters")

    monkeypatch.setattr(validation, "make_reduce_into", forbidden)
    monkeypatch.setattr(validation, "make_unary_transform", forbidden)
    monkeypatch.setattr(validation, "make_op_adapter", forbidden)
    monkeypatch.setattr(validation.cp, "asarray", forbidden)
    for length in (5, 11, 4):
        for stream, arrays in zip(streams, sources, strict=True):
            with stream:
                for source in reversed(arrays):
                    result, bad = validation.validate_carry(source, length, False)
                    assert not bad
                    np.testing.assert_array_equal(result.get(), length - 1)
    assert validation._setup.cache_info().misses == 2


def test_cached_validation_does_not_retain_caller_buffers():
    from awkward._connect.cuda._regular_carry_validation import validate_carry

    with cp.cuda.Stream(non_blocking=True) as stream:
        source = cp.full(65, -1, dtype=cp.int64)
        result, bad = validate_carry(source, 4, False)
        assert not bad
        stream.synchronize()
        refs = weakref.ref(source), weakref.ref(result)
        del source, result
    gc.collect()
    assert all(ref() is None for ref in refs)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("allow_lazy", [True, "copied"])
@pytest.mark.parametrize("values", [[0, 2], [-1, 0, -4], [-5], [-1, 4]])
def test_actual_regular_carry_cpu_parity_and_error_before_content(
    dtype, allow_lazy, values, monkeypatch
):
    cpu = ak.contents.RegularArray(ak.contents.NumpyArray(np.arange(32)), 8)
    cpu_index = ak.index.Index(np.array(values, dtype=dtype))
    with cp.cuda.Stream(non_blocking=True):
        gpu = cpu.to_backend("cuda")
        gpu_index = ak.index.Index(cp.asarray(values, dtype=dtype))
        if 4 in values:
            calls = []
            original = ak.contents.NumpyArray._carry

            def observe(self, *args, **kwargs):
                if self.backend.name == "cuda":
                    calls.append("content")
                return original(self, *args, **kwargs)

            monkeypatch.setattr(ak.contents.NumpyArray, "_carry", observe)
            with pytest.raises(IndexError):
                gpu._carry(gpu_index, allow_lazy)
            assert not calls
            with pytest.raises(IndexError):
                cpu._carry(cpu_index, allow_lazy)
        else:
            expected = cpu._carry(cpu_index, allow_lazy)
            result = gpu._carry(gpu_index, allow_lazy)
            assert ak.to_list(result) == ak.to_list(expected)
        np.testing.assert_array_equal(gpu_index.data.get(), cpu_index.data)


def test_zero_stride_alias_preserves_single_addition():
    from awkward._connect.cuda._regular_carry_validation import validate_carry

    with cp.cuda.Stream(non_blocking=True):
        base = cp.asarray([-9], dtype=cp.int64)
        source = cp.lib.stride_tricks.as_strided(base, shape=(8,), strides=(0,))
        result, invalid = validate_carry(source, 4, True)
        assert not invalid
        assert result is source
        np.testing.assert_array_equal(source.get(), [-5] * 8)
        np.testing.assert_array_equal(base.get(), [-5])


@pytest.mark.parametrize("copied", [False, True])
@pytest.mark.parametrize("step", [2, -1])
@pytest.mark.parametrize("repeats", [2, 40])
@pytest.mark.parametrize("values", [[0, 1, 2, 3], [-1, 0, -4, 4]])
def test_strided_capture_uses_snapshot_and_preserves_writeback(
    copied, step, repeats, values
):
    from awkward._connect.cuda._regular_carry_validation import validate_carry

    expected_base = np.array(values * repeats, dtype=np.int64)
    expected_source = expected_base[::step]
    expected = expected_source if copied else expected_source.copy()
    expected[expected < 0] += 4
    expected_bad = bool(np.any(expected >= 4))
    with cp.cuda.Stream(non_blocking=True):
        base = cp.asarray(values * repeats, dtype=cp.int64)
        source = base[::step]
        result, invalid = validate_carry(source, 4, copied)
        assert invalid == expected_bad
        assert (result is source) == (copied or all(x >= 0 for x in values))
        np.testing.assert_array_equal(result.get(), expected)
        np.testing.assert_array_equal(base.get(), expected_base)
