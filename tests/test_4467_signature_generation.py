# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import ast
import ctypes
import runpy
from pathlib import Path
from types import SimpleNamespace


def test_long_double_cpu_signature_without_cuda_registration(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    generator = runpy.run_path(str(root / "dev/generate-kernel-signatures.py"))
    for directory in (
        "dev",
        "awkward-cpp/src/awkward_cpp",
        "src/awkward/_connect/cuda",
    ):
        (tmp_path / directory).mkdir(parents=True)
    for name in ("kernel_signatures_py", "kernel_signatures_cuda_py"):
        monkeypatch.setitem(
            generator[name].__globals__, "CURRENT_DIR", str(tmp_path / "dev")
        )
    specification = {
        "kernels": [
            {
                "name": "example",
                "specializations": [
                    {
                        "name": name,
                        "args": [{"name": "out", "type": dtype, "dir": "out"}],
                    }
                    for name, dtype in (
                        ("example_float64", "List[double]"),
                        ("example_longdouble", "List[long double]"),
                    )
                ],
            }
        ]
    }
    assert generator["split_type"]("Const[List[long double]]") == ("long double", 1)
    generator["kernel_signatures_py"](specification)
    generator["kernel_signatures_cuda_py"](specification)
    cpu = runpy.run_path(
        str(tmp_path / "awkward-cpp/src/awkward_cpp/_kernel_signatures.py")
    )
    library = SimpleNamespace(
        example_float64=SimpleNamespace(), example_longdouble=SimpleNamespace()
    )
    cpu["by_signature"](library)
    assert library.example_float64.argtypes == [ctypes.POINTER(ctypes.c_double)]
    assert library.example_longdouble.argtypes == [ctypes.POINTER(ctypes.c_longdouble)]
    source = (tmp_path / "src/awkward/_connect/cuda/_kernel_signatures.py").read_text()
    tree = ast.parse(source)
    table = next(node.value for node in tree.body if isinstance(node, ast.Assign))
    # Inspect names, not dtype equality: longdouble aliases float64 on some hosts.
    assert len(table.args[0].elts) == 1
    names = {node.id for node in ast.walk(table) if isinstance(node, ast.Name)}
    assert "float64" in names
    assert "longdouble" not in names
