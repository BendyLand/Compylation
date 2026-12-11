"""Python-side FFI annotations and decorators for Compylation.

Importing these allows source `.py` files to remain valid, type-checkable Python
while giving the Compylation bytecode loader C-ABI linkage metadata.
"""

from __future__ import annotations

from typing import Any, Callable, Generic, TypeVar

T = TypeVar("T")


class c_ptr(Generic[T]):
    """Type annotation representing an opaque or typed C pointer (`ptr` in LLVM IR)."""


def extern_c(arg: Any = None) -> Any:
    """Declare an external C function to be linked directly by clang.

    Usage:
        @extern_c
        def fast_dot(a: list[float], b: list[float], n: int) -> float: ...

        @extern_c("cos")
        def c_cos(x: float) -> float: ...
    """
    if callable(arg):
        return arg

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        return fn

    return decorator


def export_c(arg: Any = None) -> Any:
    """Export a compiled Python function with an unmangled C ABI symbol name
    so linked C files can call it directly.

    Usage:
        @export_c
        def py_fib(n: int) -> int: ...

        @export_c("custom_c_name")
        def helper(x: float) -> float: ...
    """
    if callable(arg):
        return arg

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        return fn

    return decorator
