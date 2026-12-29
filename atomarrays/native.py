"""Compile a C file next to this module on first use, and load it."""
import ctypes
import os
import platform
import subprocess
from pathlib import Path


def load(name):
    src = Path(__file__).with_name(name)
    lib = src.with_suffix(".so")
    if not lib.exists() or lib.stat().st_mtime < src.stat().st_mtime:
        native = "-march=native" if platform.machine() == "x86_64" else "-mcpu=native"
        tmp = lib.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run(["clang", "-O3", "-ffast-math", native, "-shared", "-fPIC", str(src), "-o", str(tmp), "-lm"],
                       check=True)
        tmp.replace(lib)
    return ctypes.CDLL(str(lib))
