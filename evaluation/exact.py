from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CPP_SOURCE = HERE / "cpp" / "liarsdice_exact.cpp"


def library_path() -> Path:
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    return HERE / f"_liarsdice_exact{suffix}"


def build_exact_library(force: bool = False) -> Path:
    out = library_path()
    if out.exists() and not force and out.stat().st_mtime >= CPP_SOURCE.stat().st_mtime:
        return out
    compiler = os.environ.get("CXX", "c++")
    cmd = [
        compiler,
        "-O3",
        "-std=c++17",
        "-shared",
        "-fPIC",
        str(CPP_SOURCE),
        "-o",
        str(out),
    ]
    subprocess.run(cmd, check=True)
    return out


def _load() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(build_exact_library()))
    lib.liarsdice_exact_evaluate.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.liarsdice_exact_evaluate.restype = ctypes.c_int
    lib.liarsdice_exact_shape.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.liarsdice_exact_shape.restype = ctypes.c_int
    return lib


def strategy_shape(faces: int = 5) -> tuple[int, int]:
    lib = _load()
    rows = ctypes.c_int64()
    cols = ctypes.c_int()
    rc = lib.liarsdice_exact_shape(faces, ctypes.byref(rows), ctypes.byref(cols))
    if rc != 0:
        raise RuntimeError(f"shape query failed with code {rc}")
    return int(rows.value), int(cols.value)


def _strategy_pointer(
    arr: np.ndarray | None,
) -> tuple[ctypes.POINTER(ctypes.c_double) | None, int, np.ndarray | None]:
    if arr is None:
        return None, 0, None
    if arr.dtype != np.float64 or not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr, dtype=np.float64)
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), arr.shape[0], arr


def exact_evaluate(
    strategy0: np.ndarray | None = None,
    strategy1: np.ndarray | None = None,
    faces: int = 5,
) -> dict[str, float | int | str]:
    rows_expected, cols = strategy_shape(faces)
    for name, arr in (("strategy0", strategy0), ("strategy1", strategy1)):
        if arr is not None and arr.shape != (rows_expected, cols):
            raise ValueError(
                f"{name} must have shape {(rows_expected, cols)}, got {arr.shape}"
            )
    p0, rows0, keep0 = _strategy_pointer(strategy0)
    p1, rows1, keep1 = _strategy_pointer(strategy1)
    out = (ctypes.c_double * 3)()
    lib = _load()
    rc = lib.liarsdice_exact_evaluate(
        faces,
        cols,
        rows0,
        rows1,
        p0,
        p1,
        out,
    )
    if rc != 0:
        raise RuntimeError(f"exact evaluation failed with code {rc}")
    _ = (keep0, keep1)
    ev0, expl0, expl1 = map(float, out)
    return {
        "variant": f"liarsdice2d{faces}f",
        "faces": faces,
        "strategy_rows": rows_expected,
        "strategy_cols": cols,
        "ev_player0": ev0,
        "exploitability_player0": expl0,
        "exploitability_player1": expl1,
        "exact_exploitability": (expl0 + expl1) / 2.0,
    }


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("--faces", type=int, default=5, choices=[2, 3, 4, 5])
    args = parser.parse_args()
    print(json.dumps(exact_evaluate(faces=args.faces), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
