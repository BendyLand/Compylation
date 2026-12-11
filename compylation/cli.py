"""Command-line interface for Compylation."""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from .driver import build_native, compile_pipeline


def _add_opt_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-O",
        "--opt-level",
        default="O2",
        choices=["0", "1", "2", "3", "s", "z", "O0", "O1", "O2", "O3", "Os", "Oz"],
        help="LLVM/Clang optimization level (default: O2)",
    )


def _normalize_opt(opt: str) -> str:
    return opt if opt.startswith("O") else f"O{opt}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="compylation",
        description=(
            "Compylation: Python 3.12 bytecode to LLVM 18 IR ahead-of-time transpiler "
            "& C-linked native compiler."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # build
    p_build = sub.add_parser(
        "build",
        help="Compile a .py or .pyc file (plus optional .c/.o files) into a standalone native binary",
    )
    p_build.add_argument("input", help="Input .py or .pyc file")
    p_build.add_argument("c_files", nargs="*", help="Additional .c / .o / .a files to link directly")
    p_build.add_argument("-o", "--output", help="Output executable path (defaults to input stem)")
    p_build.add_argument(
        "--no-main",
        action="store_true",
        help="Do not emit a C main() entry point (use when a linked C file provides main())",
    )
    p_build.add_argument("--emit-llvm", help="Also write the generated LLVM .ll file to this path")
    _add_opt_arg(p_build)

    # run
    p_run = sub.add_parser(
        "run",
        help="Compile a .py or .pyc file (plus optional .c files) to a native binary and execute it",
    )
    p_run.add_argument("input", help="Input .py or .pyc file")
    p_run.add_argument("c_files", nargs="*", help="Additional .c / .o files to link directly")
    p_run.add_argument("--no-main", action="store_true", help="Linked C file provides main()")
    _add_opt_arg(p_run)

    # emit-ir
    p_ir = sub.add_parser("emit-ir", help="Transpile .py or .pyc bytecode to LLVM 18 textual IR (.ll)")
    p_ir.add_argument("input", help="Input .py or .pyc file")
    p_ir.add_argument("-o", "--output", help="Output .ll path (defaults to stdout)")
    p_ir.add_argument(
        "--opt",
        action="store_true",
        help="Run LLVM 'opt' passes (mem2reg, SROA, inlining, loop opts) on emitted IR",
    )
    p_ir.add_argument("--no-main", action="store_true", help="Omit C main() wrapper")
    _add_opt_arg(p_ir)

    # inspect
    p_insp = sub.add_parser(
        "inspect",
        help="Inspect each stage of the pipeline: CPython bytecode -> lifted SSA CIR -> LLVM IR",
    )
    p_insp.add_argument("input", help="Input .py or .pyc file")
    p_insp.add_argument(
        "--stage",
        default="all",
        choices=["all", "bytecode", "cir", "llvm", "llvm-opt"],
        help="Which pipeline stage to print (default: all)",
    )
    _add_opt_arg(p_insp)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    opt_level = _normalize_opt(args.opt_level)

    if args.command == "build":
        in_path = Path(args.input)
        out_path = Path(args.output) if args.output else Path(in_path.stem)
        built = build_native(
            input_path=in_path,
            output_path=out_path,
            c_sources=args.c_files,
            opt_level=opt_level,
            emit_c_main=not args.no_main,
            save_llvm_ir=args.emit_llvm,
        )
        print(f"Built native binary: {built}")
        return 0

    if args.command == "run":
        with tempfile.TemporaryDirectory() as tmpdir:
            bin_path = Path(tmpdir) / "app_native"
            build_native(
                input_path=args.input,
                output_path=bin_path,
                c_sources=args.c_files,
                opt_level=opt_level,
                emit_c_main=not args.no_main,
            )
            proc = subprocess.run([str(bin_path)], check=False)
            return proc.returncode

    if args.command == "emit-ir":
        art = compile_pipeline(
            args.input,
            emit_c_main=not args.no_main,
            run_llvm_opt=args.opt,
            opt_level=opt_level,
        )
        ir_text = art.optimized_llvm_ir if args.opt and art.optimized_llvm_ir else art.llvm_ir
        if args.output:
            out_p = Path(args.output)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(ir_text, encoding="utf-8")
            print(f"Wrote LLVM IR: {out_p}")
        else:
            sys.stdout.write(ir_text)
        return 0

    if args.command == "inspect":
        want_opt = args.stage in ("all", "llvm-opt")
        art = compile_pipeline(
            args.input,
            emit_c_main=True,
            run_llvm_opt=want_opt,
            opt_level=opt_level,
        )
        if args.stage in ("all", "bytecode"):
            print("=== [1/4] CPython 3.12 Bytecode Disassembly ===")
            print(art.bytecode_disasm)
        if args.stage in ("all", "cir"):
            print("=== [2/4] Lifted & Type-Inferred Compylation SSA IR (CIR) ===")
            print(art.cir.format())
        if args.stage in ("all", "llvm"):
            print("=== [3/4] Unoptimized LLVM 18 IR ===")
            print(art.llvm_ir)
        if args.stage in ("all", "llvm-opt") and art.optimized_llvm_ir:
            print(f"=== [4/4] LLVM 18 Optimized IR (-{opt_level}) ===")
            print(art.optimized_llvm_ir)
        return 0

    return 1
