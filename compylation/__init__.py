"""Compylation: Python 3.12 Bytecode to LLVM 18 IR Ahead-of-Time Transpiler."""

from .driver import CompilationArtifacts, build_native, compile_pipeline, optimize_llvm_ir
from .ffi import c_ptr, export_c, extern_c

__all__ = [
    "CompilationArtifacts",
    "build_native",
    "c_ptr",
    "compile_pipeline",
    "export_c",
    "extern_c",
    "optimize_llvm_ir",
]
__version__ = "0.1.0"
