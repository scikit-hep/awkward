# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import json
from pathlib import Path

import pytest

from tests.test_4573_indexed_deferred_diagnostics import profiles


@pytest.mark.parametrize(
    "filename, expected",
    [
        (
            r"D:\a\awkward\awkward\src\awkward\_connect\cuda\__init__.py",
            "src/awkward/_connect/cuda/__init__.py:_copy_error",
        ),
        (
            r"C:\Python\Lib\site-packages\awkward\_connect\cuda\__init__.py",
            "site-packages/awkward/_connect/cuda/__init__.py:_copy_error",
        ),
        (
            "/tmp/awkward/src/awkward/_connect/cuda/__init__.py",
            "src/awkward/_connect/cuda/__init__.py:_copy_error",
        ),
    ],
)
def test_profile_paths_classify_error_components(filename, expected):
    key = profiles.profile_key(filename, "_copy_error")
    assert key == expected
    assert profiles.error_component(key)
    assert not profiles.error_component(profiles.profile_key(filename, "unrelated"))


def test_report_is_utf8_on_non_utf8_locale(tmp_path, monkeypatch, capsys):
    original_open = Path.open

    def windows_default_open(self, mode="r", buffering=-1, encoding=None, **kwargs):
        if "b" not in mode and encoding in (None, "locale"):
            encoding = "cp1252"
        return original_open(
            self, mode, buffering=buffering, encoding=encoding, **kwargs
        )

    monkeypatch.setattr(Path, "open", windows_default_open)
    diagnostic = {"trace": {}, "profile": {}, "available_hooks": []}
    runs = {
        name: [{"sha": name, "cases": {"valid:μ": {"diagnostics": diagnostic}}}]
        for name in ("baseline", "candidate")
    }
    profiles.write_comparison(runs, tmp_path)
    report = (tmp_path / "diagnostics.md").read_text(encoding="utf-8")
    assert "valid:μ" in report
    assert "baseline → candidate" in report
    assert (
        json.loads((tmp_path / "diagnostics.json").read_text(encoding="utf-8")) == runs
    )
    assert "valid:μ" in capsys.readouterr().out
