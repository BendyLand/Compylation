"""Python algorithms compiled with `--no-main` and linked into a C host application.

Build & run:
    python3 -m compylation run --no-main examples/03_c_host_library/algo.py examples/03_c_host_library/main.c
"""

from compylation.ffi import export_c


@export_c
def py_gcd(a: int, b: int) -> int:
    while b != 0:
        a, b = b, a % b
    return a


@export_c
def py_collatz_steps(n: int) -> int:
    steps = 0
    while n > 1:
        n = (n // 2) if (n % 2 == 0) else (3 * n + 1)
        steps += 1
    return steps


@export_c
def py_banner(tag: str, score: int) -> str:
    return f"[Python->LLVM Library] {tag}: score={score}"
