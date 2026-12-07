# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import importlib.util
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

# Loading sibling CLI modules and replacing diagnostic hooks is process-global.
pytestmark = pytest.mark.thread_unsafe


@pytest.fixture
def diagnostics(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "studies/cuda_segment_hints"
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.delitem(sys.modules, "compare", raising=False)
    spec = importlib.util.spec_from_file_location(
        "segment_diagnostics", root / "diagnostics.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_trace_summary_excludes_work_outside_capture(diagnostics, tmp_path):
    path = tmp_path / "trace.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
            CREATE TABLE StringIds(id INTEGER, value TEXT);
            INSERT INTO StringIds VALUES(1,'measure'),(2,'kernel'),(3,'cudaStreamSynchronize');
            CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,text TEXT,textId INTEGER);
            INSERT INTO NVTX_EVENTS VALUES(100,200,NULL,1);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,shortName INTEGER);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(50,70,2),(120,130,2),(150,170,2),(210,250,2);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INTEGER,end INTEGER,nameId INTEGER);
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(190,195,3),(250,300,3);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start INTEGER,copyKind INTEGER,bytes INTEGER);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(160,2,16),(300,2,999);
        """)
    report = diagnostics.trace_summary(path)
    assert report["kernel_launches"] == 2
    assert report["kernel_busy_ns"] == 30
    assert report["api"] == [
        {
            "table": "CUPTI_ACTIVITY_KIND_RUNTIME",
            "name": "cudaStreamSynchronize",
            "count": 1,
            "duration_ns": 5,
        }
    ]
    assert report["copies"] == [{"kind": 2, "count": 1, "bytes": 16}]
    assert report["dtoh_bytes"] == 16


@pytest.mark.parametrize("failure", [False, True])
def test_dispatch_probes_count_and_restore_hooks(diagnostics, monkeypatch, failure):
    module = ModuleType("cuda.compute.algorithms._segmented_reduce")
    module.make_segmented_reduce = lambda: "prepared"

    class Prepared:
        def __call__(self, *, temp_storage):
            return 1024 if temp_storage is None else None

    module._SegmentedReduce = Prepared
    interop = ModuleType("cuda.compute._cccl_interop")
    interop.call_build = lambda: "built"
    jit = ModuleType("cuda.compute._jit")

    class Stateful:
        def compile(self):
            return "compiled"

    jit._StatefulOp = Stateful
    for item in (module, interop, jit):
        monkeypatch.setitem(sys.modules, item.__name__, item)
    owner = SimpleNamespace(_segmented_reduce_raw=lambda **kwargs: "executed")
    original = owner._segmented_reduce_raw
    factory = module.make_segmented_reduce
    call = Prepared.__call__

    def exercise():
        with diagnostics.dispatch_probe(owner) as report:
            assert module.make_segmented_reduce() == "prepared"
            assert interop.call_build() == "built"
            assert Stateful().compile() == "compiled"
            assert Prepared()(temp_storage=None) == 1024
            Prepared()(temp_storage=object())
            assert (
                owner._segmented_reduce_raw(
                    max_segment_size=1000000,
                    num_segments=3,
                    d_in=object(),
                    d_out=SimpleNamespace(dtype="float64"),
                    start_offsets_in=SimpleNamespace(dtype="int64"),
                    op="plus",
                )
                == "executed"
            )
            assert (
                report["factory_calls"]
                == report["native_builds"]
                == report["stateful_compiles"]
                == 1
            )
            assert report["workspace_queries"] == 1
            assert report["workspace_bytes"] == [1024]
            assert report["hints"][0]["max_segment_size"] == 1000000
            if failure:
                raise RuntimeError("diagnostic failure")

    if failure:
        with pytest.raises(RuntimeError, match="diagnostic failure"):
            exercise()
    else:
        exercise()
    assert owner._segmented_reduce_raw is original
    assert module.make_segmented_reduce is factory
    assert Prepared.__call__ is call


def test_missing_probes_are_not_reported_as_zero(diagnostics, monkeypatch):
    monkeypatch.setattr(diagnostics.importlib, "import_module", lambda name: None)
    owner = SimpleNamespace(_segmented_reduce_raw=lambda **kwargs: None)
    with diagnostics.dispatch_probe(owner) as report:
        assert report["native_builds"] is None
        assert report["stateful_compiles"] is None
        assert report["factory_calls"] is None
        assert report["workspace_queries"] is None
