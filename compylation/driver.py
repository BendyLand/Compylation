"""Compiler driver orchestrating bytecode lifting, LLVM optimization, and clang linking."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .codegen_llvm import generate_llvm_ir
from .infer import infer_module_types
from .ir import CIRModule
from .lifter import lift_module
from .loader import LoadedBytecodeModule, disassemble_module, load_bytecode_module


RUNTIME_DIR = Path(__file__).resolve().parent / "runtime"
RUNTIME_C = RUNTIME_DIR / "comp_rt.c"


@dataclass
class CompilationArtifacts:
    loaded: LoadedBytecodeModule
    bytecode_disasm: str
    cir: CIRModule
    llvm_ir: str
    optimized_llvm_ir: str | None = None


def compile_pipeline(
    input_path: str | Path,
    emit_c_main: bool = True,
    run_llvm_opt: bool = False,
    opt_level: str = "O2",
) -> CompilationArtifacts:
    """Run the full Python-bytecode-to-LLVM-IR pipeline in memory."""
    loaded = load_bytecode_module(input_path)
    disasm = disassemble_module(loaded.module_code)
    cir = infer_module_types(lift_module(loaded))
    llvm_ir = generate_llvm_ir(cir, emit_c_main=emit_c_main)
    opt_ir: str | None = None
    if run_llvm_opt:
        opt_ir = optimize_llvm_ir(llvm_ir, opt_level=opt_level)
    return CompilationArtifacts(
        loaded=loaded,
        bytecode_disasm=disasm,
        cir=cir,
        llvm_ir=llvm_ir,
        optimized_llvm_ir=opt_ir,
    )


def optimize_llvm_ir(llvm_ir: str, opt_level: str = "O2") -> str:
    """Run LLVM `opt` over textual IR to produce human-readable optimized SSA IR."""
    opt_bin = shutil.which("opt")
    if not opt_bin:
        raise RuntimeError("LLVM 'opt' binary not found in PATH")
    level = opt_level.lstrip("-")
    proc = subprocess.run(
        [opt_bin, "-S", f"-{level}"],
        input=llvm_ir,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"LLVM opt failed:\n{proc.stderr}")
    return proc.stdout


def build_native(
    input_path: str | Path,
    output_path: str | Path,
    c_sources: Sequence[str | Path] = (),
    opt_level: str = "O2",
    emit_c_main: bool = True,
    save_llvm_ir: str | Path | None = None,
    extra_clang_args: Sequence[str] = (),
) -> Path:
    """Compile `.py` or `.pyc` to LLVM IR and link directly with C sources into a native binary."""
    clang_bin = shutil.which("clang")
    if not clang_bin:
        raise RuntimeError("'clang' binary not found in PATH")

    artifacts = compile_pipeline(input_path, emit_c_main=emit_c_main, run_llvm_opt=False)
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if save_llvm_ir is not None:
        ir_p = Path(save_llvm_ir)
        ir_p.parent.mkdir(parents=True, exist_ok=True)
        ir_p.write_text(artifacts.llvm_ir, encoding="utf-8")

    level = opt_level.lstrip("-")

    with tempfile.TemporaryDirectory() as tmpdir:
        ll_path = Path(tmpdir) / f"{artifacts.loaded.name}.ll"
        ll_path.write_text(artifacts.llvm_ir, encoding="utf-8")

        cmd: list[str] = [
            clang_bin,
            f"-{level}",
            "-Wno-override-module",
            f"-I{RUNTIME_DIR}",
            str(ll_path),
            str(RUNTIME_C),
        ]
        for c_src in c_sources:
            cmd.append(str(c_src))
        cmd.extend(extra_clang_args)
        cmd.extend(["-lm", "-o", str(out_p)])

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"clang native compilation/linking failed (exit {proc.returncode}):\n{proc.stderr}"
            )

    return out_p
