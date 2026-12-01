# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

# These diagnostics patch process-global classes and use profiling tool 2.
# CI runs them normally before its separate --parallel-threads stress pass.
pytestmark = pytest.mark.thread_unsafe


spec = importlib.util.spec_from_file_location(
    "indexed_deferred_profiles",
    Path(__file__).resolve().parents[1] / "studies/indexed_deferred/profiles.py",
)
profiles = importlib.util.module_from_spec(spec)
spec.loader.exec_module(profiles)


def test_separate_diagnostic_passes_exclude_parity(tmp_path):
    cupy = SimpleNamespace(empty=np.empty, ndarray=np.ndarray)
    original = cupy.empty
    checks, cleanups = [], []

    def sample():
        return cupy.empty(2), [], 0, 0

    def check(result, errors):
        assert len(result) == 2
        assert not errors
        cupy.empty(10)  # must not inflate traced operation allocations
        checks.append(1)

    result = profiles.diagnose(
        sample,
        check,
        samples=3,
        directory=tmp_path,
        key="valid:field",
        cupy=cupy,
        cleanup=lambda: cleanups.append(1),
    )
    assert cupy.empty is original
    assert len(checks) == len(cleanups) == 6
    assert result["trace"]["allocation.cupy_empty"]["calls_per_op"] == 1
    assert Path(result["pstats"]).is_file()
    assert result["profile"]
    runs = {
        name: [{"sha": name, "cases": {"valid:field": {"diagnostics": result}}}]
        for name in ("baseline", "candidate")
    }
    profiles.write_comparison(runs, tmp_path)
    report = (tmp_path / "diagnostics.md").read_text(encoding="utf-8")
    assert "not benchmark latencies" in report
    assert "valid:field" in report


def test_trace_restores_functions_and_profile_hook_on_error():
    import sys

    target = SimpleNamespace(operation=lambda: None)
    original = target.operation
    hook = sys.getprofile()
    cupy = SimpleNamespace(ndarray=np.ndarray)
    try:
        with profiles.Trace([(target, "operation", "test")], cupy) as trace:
            with trace.capture():
                target.operation()
                raise ValueError("diagnostic failure")
    except ValueError:
        pass
    assert target.operation is original
    assert sys.getprofile() is hook
    assert trace.events["test"]["calls"] == 1


def test_invalid_transfer_profiles_persistent_error_without_copying_content(tmp_path):
    import awkward as ak
    import awkward._connect.cuda as cuda
    from awkward._backends.numpy import NumpyBackend
    from awkward._connect.cuda._index_guard import guard_index

    cupy = SimpleNamespace(empty=np.empty, ndarray=np.ndarray)
    checks = []

    def sample():
        record = cuda.CompletionRecord()
        record._resolve(ValueError("index out of range"))
        index = guard_index(ak.index.Index64(np.array([999])), record)
        layout = ak.contents.IndexedArray(index, ak.contents.NumpyArray(np.array([10])))
        try:
            layout._to_backend(NumpyBackend.instance())
        except ValueError as error:
            return None, [("call", error)], 0, 0
        raise AssertionError("invalid index was transferred")

    def check(result, errors):
        assert result is None
        assert len(errors) == 1
        assert str(errors[0][1]) == "index out of range"
        checks.append(1)

    result = profiles.diagnose(
        sample,
        check,
        samples=3,
        directory=tmp_path,
        key="indexed_indexed:32:8:bounds:to_cpu",
        cupy=cupy,
        cleanup=lambda: None,
    )
    assert len(checks) == 6
    assert "transfer.numpy_content" in result["available_hooks"]
    assert "transfer.numpy_content" not in result["trace"]
    for name in (
        "guard.validate_before_transfer",
        "completion.check",
        "exception.copy_outcome",
        "transfer.indexed_attempt",
    ):
        assert result["trace"][name]["calls_per_op"] == 1
    copied = next(key for key in result["callers"] if key.endswith(":_copy_error"))
    assert any(
        entry["caller"].endswith(":check") for entry in result["callers"][copied]
    )
    runs = {
        name: [
            {
                "sha": name,
                "cases": {
                    "indexed_indexed:32:8:bounds:to_cpu": {"diagnostics": result}
                },
            }
        ]
        for name in ("baseline", "candidate")
    }
    profiles.write_comparison(runs, tmp_path)
    report = (tmp_path / "diagnostics.md").read_text(encoding="utf-8")
    assert "content-transfer attempts before rejection: 0.000/op" in report
    assert "Error/transfer component (exclusive)" in report


@pytest.mark.parametrize(
    "filename",
    [
        "/env/site-packages/awkward/_connect/cuda/__init__.py",
        r"C:\env\site-packages\awkward\_connect\cuda\__init__.py",
    ],
)
def test_profile_paths_are_normalized_before_error_classification(filename):
    label = profiles.profile_key(filename, "_copy_error")
    assert label == "site-packages/awkward/_connect/cuda/__init__.py:_copy_error"
    assert profiles.error_component(label)


def test_reports_choose_utf8_with_non_utf8_platform_default(tmp_path, monkeypatch):
    original = Path.write_text
    encodings = []

    def platform_default(self, data, encoding=None, **kwargs):
        encodings.append(encoding)
        return original(self, data, encoding=encoding or "cp1252", **kwargs)

    monkeypatch.setattr(Path, "write_text", platform_default)
    result = {"trace": {}, "profile": {}, "callers": {}, "available_hooks": []}
    runs = {
        name: [{"sha": name, "cases": {"test": {"diagnostics": result}}}]
        for name in ("baseline", "candidate")
    }
    profiles.write_comparison(runs, tmp_path)
    assert encodings == ["utf-8", "utf-8"]
    assert "→" in (tmp_path / "diagnostics.md").read_text(encoding="utf-8")
