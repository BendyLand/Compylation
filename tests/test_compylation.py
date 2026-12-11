"""End-to-end differential & integration tests for Compylation."""

from __future__ import annotations

import py_compile
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from compylation.driver import build_native, compile_pipeline


REPO_ROOT = Path(__file__).resolve().parent.parent


class CompylationEndToEndTests(unittest.TestCase):
    def _assert_matches_cpython(self, py_source: str) -> None:
        """Verify that the native AOT binary produces byte-identical stdout and exit code to CPython."""
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            src_path = td / "prog.py"
            bin_path = td / "prog_bin"
            src_path.write_text(py_source, encoding="utf-8")

            # Run under CPython
            py_res = subprocess.run(
                [sys.executable, str(src_path)],
                capture_output=True,
                text=True,
                check=True,
            )

            # Compile Python bytecode -> LLVM IR -> Native binary and run
            build_native(src_path, bin_path, opt_level="O2")
            nat_res = subprocess.run(
                [str(bin_path)],
                capture_output=True,
                text=True,
                check=True,
            )

            self.assertEqual(nat_res.stdout, py_res.stdout)

    def test_python_arithmetic_semantics_parity(self) -> None:
        self._assert_matches_cpython(
            """
def main() -> int:
    # Python floor-div & modulo semantics differ from C sdiv/srem for negative numbers!
    print(-7 // 2, -7 % 2, 7 // -2, 7 % -2)
    print(2 ** 10, 3 ** 0, 5 ** 3)
    print(10 / 4, -7.5 // 2.0, -7.5 % 2.0)
    print((1 << 8) | 15, ~42, abs(-99), abs(-3.5))
    print(min(9, -3, 4), max(1.5, 9.25, 4.0))
    return 0

if __name__ == "__main__":
    main()
"""
        )

    def test_control_flow_and_stack_merge_phis(self) -> None:
        self._assert_matches_cpython(
            """
def classify(x, y):
    # Exercises short-circuit `or`/`and`, ternary expression, and chained comparisons
    in_band = 0 <= x < y <= 20
    picked = (x or y) if in_band else (x and y)
    return picked

def loop_torture(n):
    acc = 0
    for i in range(n, 0, -2):
        if i == 6:
            continue
        if i <= 2:
            break
        acc += i
    return acc

def main() -> int:
    print(classify(0, 15), classify(5, 10), classify(-1, 8), classify(0, 99))
    print(loop_torture(12))
    return 0

if __name__ == "__main__":
    main()
"""
        )

    def test_lists_comprehensions_and_iteration(self) -> None:
        self._assert_matches_cpython(
            """
def main() -> int:
    xs = [10, 20, 30]
    xs.append(40)
    xs[-1] = 99
    popped = xs.pop()
    squares = [k * k for k in range(8) if k % 2 == 1]
    combined = xs + squares
    zeros = [0] * 3

    total = 0
    for v in combined:
        total += v

    print(xs, popped, squares)
    print(combined, zeros, total)
    print(20 in combined, 777 in combined, 777 not in combined)
    return 0

if __name__ == "__main__":
    main()
"""
        )

    def test_strings_fstrings_and_builtins(self) -> None:
        self._assert_matches_cpython(
            """
def greet(name, count, ratio):
    bar = "=" * 3
    return f"{bar} Hello {name}! count={count:04d} ratio={ratio:.2f} ok={count > 0}"

def main() -> int:
    s = greet("LLVM", 7, 3.14159)
    print(s)
    print(len(s), s[0], s[-4], "Hello" in s, "xyz" not in s)
    print(int("1234") + 6, float("2.5") * 4.0, ord("A"), chr(66))
    return 0

if __name__ == "__main__":
    main()
"""
        )

    def test_pure_pyc_compilation_without_source_file(self) -> None:
        """Compile a `.pyc` file after deleting the `.py` source to verify pure bytecode compilation."""
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            py_path = td / "only_bytecode.py"
            pyc_path = td / "only_bytecode.pyc"
            bin_path = td / "only_bytecode_bin"

            py_path.write_text(
                """
def factorial(n):
    return 1 if n <= 1 else n * factorial(n - 1)

def main() -> int:
    print("fact(10) =", factorial(10))
    return 0
""",
                encoding="utf-8",
            )
            py_compile.compile(str(py_path), cfile=str(pyc_path), doraise=True)
            # Delete the .py source file completely!
            py_path.unlink()
            self.assertFalse(py_path.exists())
            self.assertTrue(pyc_path.exists())

            art = compile_pipeline(pyc_path, run_llvm_opt=True, opt_level="O2")
            self.assertIsNotNone(art.optimized_llvm_ir)

            build_native(pyc_path, bin_path, opt_level="O2")
            res = subprocess.run([str(bin_path)], capture_output=True, text=True, check=True)
            self.assertEqual(res.stdout.strip(), "fact(10) = 3628800")

    def test_examples_execute_cleanly(self) -> None:
        """Verify all repository examples (including bidirectional C interop and C host)."""
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)

            # Example 1: Mandelbrot + Sieve parity against CPython
            ex1 = REPO_ROOT / "examples" / "01_mandelbrot.py"
            b1 = td / "ex1"
            build_native(ex1, b1, opt_level="O3")
            r1_nat = subprocess.run([str(b1)], capture_output=True, text=True, check=True)
            r1_py = subprocess.run([sys.executable, str(ex1)], capture_output=True, text=True, check=True)
            self.assertEqual(r1_nat.stdout, r1_py.stdout)
            self.assertIn("Primes <= 50000 = 5133", r1_nat.stdout)

            # Example 2: Python -> C -> Python bidirectional signal DSP
            ex2_py = REPO_ROOT / "examples" / "02_c_signal_interop" / "signal_app.py"
            ex2_c = REPO_ROOT / "examples" / "02_c_signal_interop" / "dsp_kernels.c"
            b2 = td / "ex2"
            build_native(ex2_py, b2, c_sources=[ex2_c], opt_level="O2")
            r2 = subprocess.run([str(b2)], capture_output=True, text=True, check=True)
            self.assertIn("Samples processed: 16", r2.stdout)
            self.assertIn("Post-clip energy:", r2.stdout)

            # Example 3: C host binary calling --no-main compiled Python library
            ex3_py = REPO_ROOT / "examples" / "03_c_host_library" / "algo.py"
            ex3_c = REPO_ROOT / "examples" / "03_c_host_library" / "main.c"
            b3 = td / "ex3"
            build_native(ex3_py, b3, c_sources=[ex3_c], emit_c_main=False, opt_level="O2")
            r3 = subprocess.run([str(b3)], capture_output=True, text=True, check=True)
            self.assertIn("py_gcd(1071, 462)     = 21", r3.stdout)
            self.assertIn("py_collatz_steps(27)  = 111", r3.stdout)
            self.assertIn("score=132", r3.stdout)


if __name__ == "__main__":
    unittest.main()
