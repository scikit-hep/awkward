# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""Invocation-local, exact segment sizes derived from RegularArray metadata."""

from contextlib import contextmanager
from contextvars import ContextVar

_regular_segments = ContextVar("awkward_cuda_regular_segments", default=None)


@contextmanager
def regular_segment_size(offsets, num_segments, size):
    # Keep the actual buffer alive; never cache a hint by pointer across calls.
    token = _regular_segments.set((offsets, num_segments, size))
    try:
        yield
    finally:
        _regular_segments.reset(token)


def known_segment_size(start, stop, num_segments):
    known = _regular_segments.get()
    if known is None:
        return None
    offsets, count, size = known
    if num_segments != count or start is None or stop is None:
        return None
    # Only the two contiguous views of these exact offsets may use the hint.
    # Pointer, dtype, and stride inspection are host metadata operations.
    try:
        if (
            start.dtype != offsets.dtype
            or stop.dtype != offsets.dtype
            or start.strides != offsets.strides
            or stop.strides != offsets.strides
            or start.data.ptr != offsets.data.ptr
            or stop.data.ptr != offsets.data.ptr + offsets.itemsize
        ):
            return None
    except AttributeError:
        # Iterator-backed offsets have no array metadata to match.
        return None
    return size


def segmented_reduce(raw_reduce=None, *, max_segment_size=None, **kwargs):
    """Use exact regular metadata or retain CCCL's device-derived fallback.

    Accurate hints preserve short-segment dispatch on CCCL v1. Do not remove
    the device fallback for other backends without performance measurements.
    An explicit hint takes precedence over both metadata and device offsets.
    """
    if raw_reduce is None:
        from awkward._connect.cuda._compute import _segmented_reduce_raw

        raw_reduce = _segmented_reduce_raw
    if max_segment_size is None:
        n = kwargs.get("num_segments", 0)
        start = kwargs.get("start_offsets_in")
        stop = kwargs.get("end_offsets_in")
        max_segment_size = known_segment_size(start, stop, n)
        if max_segment_size is None and n and start is not None and stop is not None:
            try:
                max_segment_size = int((stop[:n] - start[:n]).max())
            except (TypeError, AttributeError, ValueError):
                max_segment_size = None
    return raw_reduce(**kwargs, max_segment_size=max_segment_size)
